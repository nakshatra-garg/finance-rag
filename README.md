<div align="center">

# Finance RAG

### AI-Powered Financial Document Analysis

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://langchain.com)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.3-orange.svg)](https://groq.com)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Query financial reports using natural language. Extract insights from earnings reports, balance sheets, and cash flow statements in seconds.**

[Features](#features) | [Quick Start](#quick-start) | [Demo](#demo) | [Architecture](#architecture) | [API](#api-reference)

---

</div>

## Why Finance RAG?

Analyzing financial documents is tedious. You have to dig through PDFs, find the right tables, and manually extract numbers. **Finance RAG does this automatically.**

- **Ask questions in plain English** - "What was Q2 revenue?" instead of ctrl+F
- **Smart table extraction** - Preserves structure from complex financial tables
- **Multi-document analysis** - Compare across quarters and years
- **Lightning fast** - Powered by Groq's 300+ tokens/sec inference
- **Privacy first** - Runs locally, your documents never leave your machine

## Features

| Feature | Description |
|---------|-------------|
| **Hybrid PDF Processing** | Camelot for native tables + Tesseract OCR for scanned pages |
| **Intelligent Chunking** | Financial tables kept whole, text split with context overlap |
| **Multi-Model Support** | Switch between Llama 3.3 70B, DeepSeek R1, and more |
| **Perplexity Integration** | Real-time web search for live market data |
| **Cash Flow Analysis** | Automatic extraction and health scoring |
| **Vector Search** | ChromaDB with sentence-transformers embeddings |
| **CLI + Web UI** | Command-line for power users, Gradio UI for everyone else |

## Quick Start

### Prerequisites

- Python 3.8+
- [Groq API Key](https://console.groq.com/keys) (free tier available)
- Ghostscript ([download](https://ghostscript.com/releases/gsdnld.html))
- Tesseract OCR ([download](https://github.com/UB-Mannheim/tesseract/wiki))

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/finance-rag.git
cd finance-rag

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Run

```bash
python cli.py
```

## Demo

```
==================================================
  Finance RAG System
==================================================

> upload ./data
[OK] Uploaded 3 file(s), 847 chunks
  - Results_Q1_FY26.pdf: 285 chunks, 12 tables
  - Results_Q2_FY26.pdf: 298 chunks, 14 tables
  - Results_Q4_FY25.pdf: 264 chunks, 11 tables

> ask What was the revenue growth from Q1 to Q2 FY26?

Revenue from operations grew from Rs. 4,017.66 Crores in Q1 FY26
to Rs. 4,525.78 Crores in Q2 FY26, representing a QoQ growth of 12.6%.

Sources:
  - Results_Q2_FY26.pdf, Page 2 (table)
  - Results_Q1_FY26.pdf, Page 2 (table)

> cashflow September 2025

Cash Flow Statement Summary - September 2025
============================================================
A. OPERATING ACTIVITIES:     Rs.    1530.43 Cr
B. INVESTING ACTIVITIES:     Rs.   -1034.41 Cr
C. FINANCING ACTIVITIES:     Rs.    -640.63 Cr
------------------------------------------------------------
NET CHANGE IN CASH:          Rs.    -144.61 Cr

Pattern: [++] IDEAL - Generating cash, investing in growth,
         returning excess to shareholders
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Finance RAG                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────┐    ┌──────────────┐    ┌───────────────────┐    │
│   │   PDF    │───▶│   Processor  │───▶│    ChromaDB       │    │
│   │  Upload  │    │  (Camelot +  │    │  (Vector Store)   │    │
│   └──────────┘    │   Tesseract) │    └─────────┬─────────┘    │
│                   └──────────────┘              │               │
│                                                 │               │
│   ┌──────────┐    ┌──────────────┐              │               │
│   │   User   │───▶│   Query      │◀─────────────┘               │
│   │  Query   │    │   Engine     │                              │
│   └──────────┘    └──────┬───────┘                              │
│                          │                                       │
│                          ▼                                       │
│                   ┌──────────────┐    ┌───────────────────┐     │
│                   │   LLM API    │───▶│     Response      │     │
│                   │ (Groq/PPLX)  │    │   + Sources       │     │
│                   └──────────────┘    └───────────────────┘     │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
finance-rag/
├── cli.py                    # Interactive command-line interface
├── rag_system.py             # Core RAG logic
├── pdf_processor.py          # PDF parsing (tables + OCR)
├── financial_analyzer.py     # Cash flow extraction & analysis
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
│
├── data/                     # Sample financial reports
│   ├── Results_Q1_FY26.pdf
│   ├── Results_Q2_FY26.pdf
│   └── Results_Q4_FY25.pdf
│
├── deploy/                   # Deployment configs
│   ├── app.py                # Gradio web interface
│   ├── Dockerfile            # Docker deployment
│   └── README.md             # Deployment guide
│
└── docs/                     # Documentation
    ├── TECHNICAL_DEEP_DIVE.md
    ├── ARCHITECTURE_VISUAL.md
    └── DESIGN_DECISIONS_FAQ.md
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `upload <path>` | Upload PDF file or folder |
| `ask <question>` | Ask a question about your documents |
| `docs` | List uploaded documents |
| `cashflow [period]` | Extract and analyze cash flow statement |
| `model` | List available LLM models |
| `model <name>` | Switch to a different model |
| `debug <query>` | Show retrieved chunks for debugging |
| `clear` | Remove all documents |
| `help` | Show all commands |
| `exit` | Quit the application |

## Available Models

### Groq (Fast, Document-focused)
- `llama-3.3-70b-versatile` - Best quality (default)
- `llama-3.1-8b-instant` - Fastest responses
- `deepseek-r1-distill-llama-70b` - Best for reasoning

### Perplexity (Web Search)
- `llama-3.1-sonar-small-128k-online` - Fast + web search
- `llama-3.1-sonar-large-128k-online` - Better quality + web search

## Configuration

Create a `.env` file:

```env
# Required: Get free key at https://console.groq.com/keys
GROQ_API_KEY=gsk_your_key_here

# Optional: For real-time market data
PERPLEXITY_API_KEY=pplx-your_key_here
```

## Deployment

### Hugging Face Spaces (Recommended)

```bash
# The deploy/ folder contains everything needed
cd deploy/hf_space
# Follow instructions in deploy/README.md
```

### Docker

```bash
docker build -t finance-rag -f deploy/Dockerfile .
docker run -p 7860:7860 -e GROQ_API_KEY=xxx finance-rag
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| **LLM** | Groq (Llama 3.3 70B) / Perplexity |
| **Embeddings** | sentence-transformers/all-MiniLM-L6-v2 |
| **Vector DB** | ChromaDB |
| **PDF Parsing** | PyMuPDF + Camelot + Tesseract |
| **Framework** | LangChain |
| **Web UI** | Gradio |

## Performance

| Metric | Value |
|--------|-------|
| Query latency | ~1-2 seconds |
| Token throughput | 300-600 tok/s (Groq) |
| Embedding speed | 2500 sentences/sec |
| Memory footprint | ~200 MB |

## Roadmap

- [ ] Multi-language support
- [ ] Excel/CSV file support
- [ ] Comparative analysis across companies
- [ ] Custom fine-tuned financial model
- [ ] API server mode
- [ ] Slack/Teams integration

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Troubleshooting

<details>
<summary><b>Ghostscript not found</b></summary>

Make sure Ghostscript is installed and in PATH:
```bash
gs --version  # Should show version number
```
</details>

<details>
<summary><b>Database locked error</b></summary>

Close any running CLI instances and try again. If the issue persists:
```bash
rm -rf chroma_db/
python cli.py
> upload ./data
```
</details>

<details>
<summary><b>No tables extracted</b></summary>

Some PDFs have tables as images. Make sure Tesseract is installed for OCR:
```bash
tesseract --version
```
</details>

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.
## Acknowledgments

- [LangChain](https://langchain.com) for the RAG framework
- [Groq](https://groq.com) for lightning-fast inference
- [ChromaDB](https://trychroma.com) for vector storage
- [Camelot](https://camelot-py.readthedocs.io) for table extraction

---

<div align="center">

**If this project helped you, please consider giving it a star!**

[![Star History Chart](https://api.star-history.com/svg?repos=nakshatra-garg/finance-rag&type=Date)](https://star-history.com/#nakshatra-garg/finance-rag&Date)

</div>
