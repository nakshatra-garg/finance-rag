"""
RAG System - Query your PDF documents using natural language.
Uses Groq for LLM and ChromaDB for vector storage.
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, List, Any, Optional, TYPE_CHECKING
from dotenv import load_dotenv

if TYPE_CHECKING:
    from langchain_core.documents import Document

load_dotenv()


class RAGSystem:
    """RAG system for PDF document Q&A."""

    # Available Groq models (name -> description)
    AVAILABLE_MODELS = {
        "llama-3.3-70b-versatile": "Llama 3.3 70B - Best quality (default)",
        "llama-3.1-8b-instant": "Llama 3.1 8B - Fast, small context (6K TPM limit)",
        "meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4 Scout 17B - New Llama 4",
        "moonshotai/kimi-k2-instruct": "Kimi K2 - Moonshot AI model",
        "compound-beta": "Groq Compound - Multi-model routing",
    }

    def __init__(
        self,
        chroma_dir: str = "chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "llama-3.3-70b-versatile"
    ):
        self.chroma_dir = Path(chroma_dir)
        self.embedding_model = embedding_model
        self.llm_model = llm_model

        # Check API key
        self._api_key = os.getenv("GROQ_API_KEY")
        if not self._api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")

        # Lazy-loaded components (speeds up startup)
        self._processor = None
        self._embeddings = None
        self._llm = None
        self._vectorstore = None

        # Load registry only (fast)
        self._document_registry: Dict[str, Dict] = {}
        self._load_registry()

    @property
    def processor(self):
        """Lazy load PDF processor."""
        if self._processor is None:
            from pdf_processor import PDFProcessor
            self._processor = PDFProcessor()
        return self._processor

    @property
    def embeddings(self):
        """Lazy load embeddings model."""
        if self._embeddings is None:
            print("[INFO] Loading embedding model...")
            from langchain_community.embeddings import HuggingFaceEmbeddings
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
        return self._embeddings

    @property
    def llm(self):
        """Lazy load LLM."""
        if self._llm is None:
            from langchain_groq import ChatGroq
            self._llm = ChatGroq(model=self.llm_model, temperature=0.1, api_key=self._api_key)
        return self._llm

    @property
    def vectorstore(self):
        """Lazy load vector store."""
        if self._vectorstore is None and self.chroma_dir.exists():
            self._vectorstore = self._init_vectorstore()
        return self._vectorstore

    @vectorstore.setter
    def vectorstore(self, value):
        self._vectorstore = value

    def _init_vectorstore(self):
        """Load existing vector store if available."""
        if self.chroma_dir.exists():
            try:
                from langchain_community.vectorstores import Chroma
                return Chroma(
                    persist_directory=str(self.chroma_dir),
                    embedding_function=self.embeddings
                )
            except Exception:
                pass
        return None

    def _load_registry(self):
        """Load document registry from disk."""
        registry_path = self.chroma_dir / "document_registry.json"
        if registry_path.exists():
            with open(registry_path, 'r') as f:
                self._document_registry = json.load(f)

    def _save_registry(self):
        """Save document registry to disk."""
        self.chroma_dir.mkdir(exist_ok=True)
        registry_path = self.chroma_dir / "document_registry.json"
        with open(registry_path, 'w') as f:
            json.dump(self._document_registry, f, indent=2)

    def upload(self, path: str) -> Dict[str, Any]:
        """Upload PDF file or folder of PDFs."""
        path = Path(path)

        if path.is_file() and path.suffix.lower() == '.pdf':
            docs = self.processor.process_pdf(path)
            file_stats = {
                path.name: {
                    "chunks": len(docs),
                    "tables": sum(1 for d in docs if d.metadata.get("chunk_type") == "table")
                }
            }
            result = {"documents": docs, "files_processed": 1, "file_stats": file_stats}
        elif path.is_dir():
            result = self.processor.process_folder(path)
        else:
            raise ValueError(f"Invalid path: {path}")

        documents = result["documents"]
        if not documents:
            return {"files_processed": 0, "chunks_created": 0, "file_stats": result.get("file_stats", {})}

        # Add to vector store
        from langchain_community.vectorstores import Chroma
        if self.vectorstore is None:
            self._vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=str(self.chroma_dir)
            )
        else:
            self.vectorstore.add_documents(documents)

        # Update registry
        for filename, stats in result["file_stats"].items():
            if "error" not in stats:
                self._document_registry[filename] = stats
        self._save_registry()

        return {
            "files_processed": result["files_processed"],
            "chunks_created": len(documents),
            "file_stats": result["file_stats"]
        }

    def query(self, question: str, k: int = 12, debug: bool = False) -> Dict[str, Any]:
        """Ask a question about the uploaded documents."""
        if self.vectorstore is None:
            return {"answer": "No documents uploaded. Use 'upload <path>' first.", "sources": []}

        # Find relevant chunks - prioritize tables for numerical questions
        docs = self.vectorstore.similarity_search(question, k=k)

        if not docs:
            return {"answer": "No relevant information found.", "sources": []}

        # Sort to put tables first (they often have the key data)
        docs = sorted(docs, key=lambda d: 0 if d.metadata.get("chunk_type") == "table" else 1)

        # Build context and generate answer
        context = self._build_context(docs)

        if debug:
            print("\n" + "="*50)
            print("DEBUG: Retrieved context")
            print("="*50)
            print(context[:2000] + "..." if len(context) > 2000 else context)
            print("="*50 + "\n")

        prompt = self._build_prompt(question, context)
        response = self.llm.invoke(prompt)

        # Collect sources
        sources = []
        seen = set()
        for doc in docs:
            key = (doc.metadata.get("source_file", ""), doc.metadata.get("page", 0))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": doc.metadata.get("source_file", "Unknown"),
                    "page": doc.metadata.get("page", "N/A"),
                    "type": doc.metadata.get("chunk_type", "text")
                })

        return {"answer": response.content, "sources": sources}

    def _build_context(self, docs: List["Document"]) -> str:
        """Build context string from retrieved documents."""
        parts = []
        for doc in docs:
            source = doc.metadata.get("source_file", "Unknown")
            page = doc.metadata.get("page", "N/A")
            chunk_type = doc.metadata.get("chunk_type", "text")
            parts.append(f"[{source}, Page {page}, {chunk_type}]\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    def _build_prompt(self, question: str, context: str) -> str:
        """Build prompt for the LLM."""
        return f"""You are a financial analyst. Answer using ONLY the context below.

CONTEXT:
{context}

QUESTION: {question}

DATE TO QUARTER MAPPING (use this to identify quarters):
- "30th Sept, 2025" or "Sept 2025" = Q2 FY26
- "30th June, 2025" or "June 2025" = Q1 FY26
- "31st March, 2025" or "March 2025" = Q4 FY25

IMPORTANT:
- Focus ONLY on Q4 FY25, Q1 FY26, and Q2 FY26 data
- IGNORE any data from Q3 FY25 or earlier (Sept 2024 or before)
- "Revenue from operations" is the main revenue line
- Numbers are in Crores (Rs.)
- QoQ Growth = ((Current - Previous) / Previous) * 100
- Standalone = company only, Consolidated = company + subsidiaries

If data is not available for the requested quarters, say so clearly.

ANSWER:"""

    def get_stats(self) -> Dict[str, Any]:
        """Get document statistics."""
        if not self._document_registry:
            return {"total_documents": 0, "total_chunks": 0, "documents": []}

        total_chunks = sum(s.get("chunks", 0) for s in self._document_registry.values())
        documents = [
            {"filename": f, "chunks": s.get("chunks", 0), "tables": s.get("tables", 0)}
            for f, s in self._document_registry.items()
        ]

        return {
            "total_documents": len(self._document_registry),
            "total_chunks": total_chunks,
            "documents": documents
        }

    def clear(self) -> Dict[str, Any]:
        """Remove all documents."""
        if self.chroma_dir.exists():
            shutil.rmtree(self.chroma_dir)
        self.vectorstore = None
        self._document_registry = {}
        return {"status": "cleared", "message": "All documents removed."}

    def debug_search(self, question: str, k: int = 5):
        """Debug: Show what chunks are retrieved for a question."""
        if self.vectorstore is None:
            print("No documents uploaded.")
            return

        docs = self.vectorstore.similarity_search(question, k=k)

        print(f"\nQuery: {question}")
        print(f"Retrieved {len(docs)} chunks:\n")

        for i, doc in enumerate(docs):
            print(f"--- Chunk {i+1} ---")
            print(f"Source: {doc.metadata.get('source_file')}, Page {doc.metadata.get('page')}")
            print(f"Type: {doc.metadata.get('chunk_type')}")
            print(f"Content preview: {doc.page_content[:300]}...")
            print()

    def set_model(self, model_name: str) -> bool:
        """Switch to a different LLM model."""
        if model_name not in self.AVAILABLE_MODELS:
            print(f"Unknown model: {model_name}")
            print("Available models:")
            for name, desc in self.AVAILABLE_MODELS.items():
                print(f"  {name}: {desc}")
            return False

        self.llm_model = model_name
        self._llm = None  # Reset to force reload
        print(f"[OK] Switched to {model_name}")
        return True

    def list_models(self):
        """List available LLM models."""
        print(f"\nAvailable models (current: {self.llm_model}):\n")
        for name, desc in self.AVAILABLE_MODELS.items():
            marker = " *" if name == self.llm_model else ""
            print(f"  {name}{marker}")
            print(f"    {desc}")
        print()


if __name__ == "__main__":
    print("Initializing RAG System...")
    try:
        rag = RAGSystem()
        stats = rag.get_stats()
        print(f"Documents: {stats['total_documents']}, Chunks: {stats['total_chunks']}")
    except Exception as e:
        print(f"Error: {e}")
