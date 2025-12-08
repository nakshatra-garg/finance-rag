# PDF RAG System

A simple RAG (Retrieval-Augmented Generation) system for querying PDF documents. Extracts tables smartly and preserves their structure.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up your Groq API key
# Copy .env.example to .env and add your API key:
# GROQ_API_KEY=your_key_here
# Get a free key at: https://console.groq.com/keys

# 3. Run the CLI
python cli.py
```

## Usage

```
> upload ./data                    # Upload PDFs or folder
> docs                             # See what's uploaded
> ask What was the revenue in Q2?  # Ask questions
> debug revenue                    # See retrieved chunks (debugging)
> model                            # List available LLM models
> model llama-3.3-70b-versatile    # Switch to a different model
> clear                            # Remove all docs
> help                             # Show all commands
> exit                             # Quit
```

## Files

```
├── cli.py                 # Run this - main entry point
├── rag_system.py          # RAG logic (upload, query, etc.)
├── pdf_processor.py       # PDF parsing (tables + text)
├── requirements.txt       # Dependencies
├── .env                   # Configs
├── .gitignore             # Excludes secrets & generated files
├── data/                  # Sample PDFs (financial reports)
│   ├── Results_Q1_FY26.pdf
│   ├── Results_Q2_FY26.pdf
│   └── Results_Q4_FY25.pdf
└── chroma_db/             # Vector database (generated)
```


## Requirements

- Python 3.8+
- **Ghostscript** (for Camelot table extraction)
  - Download: https://ghostscript.com/releases/gsdnld.html
  - Add to PATH after install
- **Poppler** (for OCR on image pages)
  - Download: https://github.com/osber/poppler-windows/releases
  - Extract and add `bin` folder to PATH
- **Tesseract OCR** (for image-based pages)
  - Download: https://github.com/UB-Mannheim/tesseract/wiki
  - Add to PATH after install
- **Groq API key**
  - Get one: https://console.groq.com/keys


## Troubleshooting

### Missing Dependencies
```bash
pip install -r requirements.txt
```

### Ghostscript Not Found
Make sure Ghostscript is installed and added to your PATH. Test with:
```bash
gs --version  # Should show Ghostscript version
```

### No Documents Loading
Check that `.env` has your `GROQ_API_KEY` set correctly.
