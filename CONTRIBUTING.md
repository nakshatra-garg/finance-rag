# Contributing to Finance RAG

Thanks for your interest in contributing!

## Getting Started

1. Fork the repository and create a branch from `main`.
2. Set up a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your API key(s). Never commit `.env` or sensitive financial documents.

## Making Changes

- Keep changes focused and small, with clear commit messages.
- Do not commit large binary PDFs, vector database folders, or credentials.
- Test your changes locally against a sample document via `cli.py` before opening a pull request.

## Pull Requests

- Describe what changed, why, and how you tested it.
- Reference any related issue if applicable.

## Issues

When opening an issue, include your Python version, OS, steps to reproduce, and any relevant error output (with secrets redacted).
