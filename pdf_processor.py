"""
PDF Processor - Extracts tables and text from PDFs.
Tables are converted to markdown and kept as single chunks.
Supports OCR for image-based pages and image-based table extraction.
"""

import os
import re
import warnings
import fitz  # PyMuPDF
import camelot
import pandas as pd
import pytesseract
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from pdf2image import convert_from_path
from PIL import Image
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# img2table for scanned PDF table extraction
try:
    from img2table.document import PDF as Img2TablePDF
    from img2table.ocr import TesseractOCR
    IMG2TABLE_AVAILABLE = True
except ImportError:
    IMG2TABLE_AVAILABLE = False

# Suppress camelot warnings about image-based pages
warnings.filterwarnings('ignore', message='.*image-based.*')

# Add poppler to PATH if installed at common location
POPPLER_PATH = r"C:\poppler\Library\bin"
if os.path.exists(POPPLER_PATH) and POPPLER_PATH not in os.environ.get("PATH", ""):
    os.environ["PATH"] = POPPLER_PATH + os.pathsep + os.environ.get("PATH", "")

# Add tesseract to PATH if installed at common location
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR"
if os.path.exists(TESSERACT_PATH) and TESSERACT_PATH not in os.environ.get("PATH", ""):
    os.environ["PATH"] = TESSERACT_PATH + os.pathsep + os.environ.get("PATH", "")
    pytesseract.pytesseract.tesseract_cmd = os.path.join(TESSERACT_PATH, "tesseract.exe")


@dataclass
class TableInfo:
    """Extracted table with metadata."""
    page: int
    table_index: int
    dataframe: pd.DataFrame
    bbox: tuple


class PDFProcessor:
    """Extracts tables (as markdown) and text from PDFs. Uses OCR for images."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def process_pdf(self, pdf_path: Path) -> List[Document]:
        """Process a single PDF, returns list of document chunks."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        documents = []
        filename = pdf_path.name

        # Extract tables (auto-detects scanned vs native)
        tables, is_scanned = self._extract_tables(pdf_path)
        table_docs = self._tables_to_documents(tables, filename)
        documents.extend(table_docs)

        # Extract text (with OCR for scanned pages)
        text_docs = self._extract_text(pdf_path, filename, is_scanned)
        documents.extend(text_docs)

        return documents

    def process_folder(self, folder_path: Path) -> Dict[str, Any]:
        """Process all PDFs in a folder."""
        folder_path = Path(folder_path)
        if not folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        all_documents = []
        file_stats = {}

        pdf_files = list(folder_path.glob("*.pdf")) + list(folder_path.glob("*.PDF"))

        for pdf_path in pdf_files:
            try:
                docs = self.process_pdf(pdf_path)
                all_documents.extend(docs)

                table_count = sum(1 for d in docs if d.metadata.get("chunk_type") == "table")
                file_stats[pdf_path.name] = {
                    "chunks": len(docs),
                    "tables": table_count
                }
            except Exception as e:
                print(f"Warning: Failed to process {pdf_path.name}: {e}")
                file_stats[pdf_path.name] = {"error": str(e)}

        return {
            "documents": all_documents,
            "files_processed": len([f for f in file_stats if "error" not in file_stats[f]]),
            "file_stats": file_stats
        }

    def _extract_tables(self, pdf_path: Path) -> Tuple[List[TableInfo], bool]:
        """Hybrid table extraction - uses the right tool for each PDF type.

        - Scanned PDFs → img2table (OCR-based)
        - Native text PDFs → Camelot (text-based)
        - Falls back to the other method if primary fails

        Returns (tables, is_scanned) tuple."""
        tables = []
        is_scanned = self._is_scanned_pdf(pdf_path)

        if is_scanned:
            # Scanned PDF: Use img2table (OCR)
            img_tables = self._extract_tables_from_images(pdf_path)
            if img_tables:
                tables.extend(img_tables)
            else:
                # Fallback to Camelot if img2table fails
                tables.extend(self._extract_tables_camelot(pdf_path))
        else:
            # Native text PDF: Use Camelot first
            camelot_tables = self._extract_tables_camelot(pdf_path)
            if camelot_tables:
                tables.extend(camelot_tables)
            else:
                # Fallback to img2table if Camelot finds nothing
                img_tables = self._extract_tables_from_images(pdf_path)
                tables.extend(img_tables)

        return tables, is_scanned

    def _extract_tables_camelot(self, pdf_path: Path) -> List[TableInfo]:
        """Extract tables using Camelot (best for native text PDFs)."""
        tables = []
        try:
            camelot_tables = camelot.read_pdf(str(pdf_path), pages='all', flavor='lattice')
            if len(camelot_tables) == 0:
                camelot_tables = camelot.read_pdf(str(pdf_path), pages='all', flavor='stream')

            for i, table in enumerate(camelot_tables):
                if table.df.shape[0] >= 2 and table.df.shape[1] >= 2:
                    tables.append(TableInfo(
                        page=table.page,
                        table_index=i,
                        dataframe=table.df,
                        bbox=table._bbox if hasattr(table, '_bbox') else (0, 0, 0, 0)
                    ))

            if tables:
                print(f"  [Camelot] Found {len(tables)} tables in {pdf_path.name}")

        except Exception as e:
            print(f"Warning: Camelot table extraction failed: {e}")

        return tables

    def _is_scanned_pdf(self, pdf_path: Path) -> bool:
        """Check if PDF is scanned (image-based) by looking for text on first few pages."""
        try:
            doc = fitz.open(pdf_path)
            text_found = False
            pages_to_check = min(3, len(doc))

            for page_num in range(pages_to_check):
                page = doc[page_num]
                text = page.get_text("text").strip()
                if len(text) > 100:  # Meaningful text found
                    text_found = True
                    break

            doc.close()
            return not text_found
        except Exception:
            return False

    def _extract_tables_from_images(self, pdf_path: Path) -> List[TableInfo]:
        """Extract tables from scanned PDF using img2table."""
        tables = []

        if not IMG2TABLE_AVAILABLE:
            return tables

        try:
            # Initialize OCR - img2table uses PATH or n_threads parameter
            ocr = TesseractOCR(lang="eng", n_threads=1)

            # Extract tables from PDF
            pdf_doc = Img2TablePDF(src=str(pdf_path))
            extracted = pdf_doc.extract_tables(ocr=ocr, implicit_rows=True, min_confidence=30)

            table_index = 0
            for page_num, page_tables in extracted.items():
                for table in page_tables:
                    if table.df is not None and table.df.shape[0] >= 2 and table.df.shape[1] >= 2:
                        tables.append(TableInfo(
                            page=page_num + 1,  # 1-indexed
                            table_index=table_index,
                            dataframe=table.df,
                            bbox=(0, 0, 0, 0)
                        ))
                        table_index += 1

            if len(tables) > 0:
                print(f"  [img2table] Found {len(tables)} tables in {pdf_path.name}")

        except Exception as e:
            print(f"Warning: img2table failed for {pdf_path.name}: {e}")

        return tables

    def _extract_quarter_from_filename(self, filename: str) -> str:
        """Extract quarter info from filename like 'Results_Q2_FY26.pdf' -> 'Q2 FY26'."""
        quarter_match = re.search(r'Q([1-4]).*?FY(\d{2})', filename, re.IGNORECASE)
        if quarter_match:
            q_num = quarter_match.group(1)
            fy = quarter_match.group(2)
            return f"Q{q_num} FY{fy}"
        return ""

    def _tables_to_documents(self, tables: List[TableInfo], filename: str) -> List[Document]:
        """Convert tables to Document objects with markdown content."""
        documents = []
        quarter_info = self._extract_quarter_from_filename(filename)

        for table in tables:
            markdown = self._dataframe_to_markdown(table.dataframe)

            # Add quarter context for better retrieval
            if quarter_info:
                content = f"Financial Results for {quarter_info}\n"
                content += f"Quarter: {quarter_info} | Source: {filename} | Page {table.page}\n\n"
                content += f"{markdown}"
            else:
                content = f"Table from {filename} (Page {table.page}):\n\n{markdown}"

            doc = Document(
                page_content=content,
                metadata={
                    "source_file": filename,
                    "page": table.page,
                    "table_index": table.table_index,
                    "chunk_type": "table",
                    "quarter": quarter_info,
                    "rows": table.dataframe.shape[0],
                    "cols": table.dataframe.shape[1]
                }
            )
            documents.append(doc)

        return documents

    def _clean_table_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and reconstruct table structure from OCR output.

        Handles common OCR issues:
        - Header text split across multiple rows
        - Quarter indicators (Q1, Q2, FY25, etc.) in separate rows
        - Duplicate column labels
        """
        df = df.fillna("")
        df = df.astype(str)

        # Remove completely empty rows/columns
        df = df.loc[:, (df != "").any(axis=0)]
        df = df.loc[(df != "").any(axis=1)]

        if df.empty or len(df) < 2:
            return df

        # Detect header rows - rows with quarter/date indicators or mostly non-numeric
        header_rows = []
        quarter_pattern = re.compile(r'(Q[1-4]|FY\d{2}|Quarter|Year|ended|March|June|Sept|Dec|\d{4})', re.IGNORECASE)

        for idx in range(min(5, len(df))):  # Check first 5 rows
            row = df.iloc[idx]
            row_text = " ".join(str(cell).strip() for cell in row)

            # Row is likely a header if it contains quarter indicators
            has_quarter_info = bool(quarter_pattern.search(row_text))

            # Or if it's mostly non-numeric text
            non_empty_cells = [c for c in row if str(c).strip()]
            if non_empty_cells:
                numeric_ratio = sum(1 for c in non_empty_cells if self._is_numeric(str(c))) / len(non_empty_cells)
                is_text_row = numeric_ratio < 0.3
            else:
                is_text_row = False

            if has_quarter_info or (is_text_row and idx < 3):
                header_rows.append(idx)

        # If multiple header rows found, merge them
        if len(header_rows) > 1:
            # Merge header rows into one
            merged_header = []
            num_cols = len(df.columns)

            for col_idx in range(num_cols):
                col_parts = []
                for row_idx in header_rows:
                    cell = str(df.iloc[row_idx, col_idx]).strip()
                    if cell and cell not in col_parts:
                        col_parts.append(cell)
                merged_header.append(" ".join(col_parts))

            # Create new dataframe with merged header
            data_start = max(header_rows) + 1
            if data_start < len(df):
                new_df = df.iloc[data_start:].copy()
                new_df.columns = range(len(new_df.columns))

                # Prepend merged header as first row
                header_df = pd.DataFrame([merged_header])
                new_df = pd.concat([header_df, new_df], ignore_index=True)
                return new_df

        return df

    def _dataframe_to_markdown(self, df: pd.DataFrame) -> str:
        """Convert DataFrame to markdown table."""
        # First clean up the table structure
        df = self._clean_table_structure(df)

        if df.empty:
            return ""

        first_row = df.iloc[0].tolist()
        lines = []

        # Check if first row is a header
        has_header = any(cell.strip() and not self._is_numeric(cell) for cell in first_row)

        if has_header:
            header = " | ".join(str(cell).strip().replace("\n", " ") for cell in first_row)
            lines.append(f"| {header} |")
            lines.append("|" + "|".join(["---"] * len(first_row)) + "|")
            data_start = 1
        else:
            header = " | ".join(f"Col{i+1}" for i in range(len(df.columns)))
            lines.append(f"| {header} |")
            lines.append("|" + "|".join(["---"] * len(df.columns)) + "|")
            data_start = 0

        for idx in range(data_start, len(df)):
            row = df.iloc[idx]
            row_str = " | ".join(str(cell).strip().replace("\n", " ") for cell in row)
            lines.append(f"| {row_str} |")

        return "\n".join(lines)

    def _is_numeric(self, value: str) -> bool:
        """Check if string is a number."""
        try:
            clean = value.replace(",", "").replace("(", "-").replace(")", "").strip()
            float(clean)
            return True
        except (ValueError, AttributeError):
            return False

    def _extract_text(self, pdf_path: Path, filename: str, is_scanned: bool = False) -> List[Document]:
        """Extract text using PyMuPDF, with OCR for scanned pages."""
        documents = []

        try:
            doc = fitz.open(pdf_path)

            for page_num in range(len(doc)):
                page = doc[page_num]

                # For scanned PDFs, always use OCR
                if is_scanned:
                    text = self._ocr_page(pdf_path, page_num)
                else:
                    text = page.get_text("text")
                    # Fallback to OCR if no text found
                    if not text.strip():
                        text = self._ocr_page(pdf_path, page_num)

                text = self._clean_text(text)

                if not text.strip():
                    continue

                page_doc = Document(
                    page_content=text,
                    metadata={
                        "source_file": filename,
                        "page": page_num + 1,
                        "chunk_type": "text"
                    }
                )

                chunks = self.text_splitter.split_documents([page_doc])
                for i, chunk in enumerate(chunks):
                    chunk.metadata["chunk_index"] = i

                documents.extend(chunks)

            doc.close()

        except Exception as e:
            print(f"Warning: Text extraction failed: {e}")

        return documents

    def _ocr_page(self, pdf_path: Path, page_num: int) -> str:
        """OCR a single page using pytesseract."""
        try:
            # Convert specific page to image
            images = convert_from_path(
                str(pdf_path),
                first_page=page_num + 1,
                last_page=page_num + 1,
                dpi=300
            )

            if images:
                text = pytesseract.image_to_string(images[0])
                return text

        except Exception as e:
            err_str = str(e).lower()
            # Only warn once about missing dependencies
            if "poppler" in err_str and not getattr(self, '_poppler_warned', False):
                print("Warning: Poppler not installed. OCR disabled.")
                print("  Install: https://github.com/osber/poppler-windows/releases")
                self._poppler_warned = True
            elif "tesseract" in err_str and not getattr(self, '_tesseract_warned', False):
                print("Warning: Tesseract not installed. OCR disabled.")
                print("  Install: https://github.com/UB-Mannheim/tesseract/wiki")
                self._tesseract_warned = True
            elif "poppler" not in err_str and "tesseract" not in err_str:
                print(f"Warning: OCR failed for page {page_num + 1}: {e}")

        return ""

    def _clean_text(self, text: str) -> str:
        """Clean up extracted text."""
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        text = re.sub(r'Page \d+ of \d+', '', text)
        return text.strip()


if __name__ == "__main__":
    processor = PDFProcessor()
    data_folder = Path("data")

    if not data_folder.exists():
        print("No 'data' folder found.")
    else:
        print("Processing PDFs...")
        result = processor.process_folder(data_folder)
        print(f"Processed {result['files_processed']} files, {len(result['documents'])} chunks")
