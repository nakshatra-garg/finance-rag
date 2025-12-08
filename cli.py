#!/usr/bin/env python3
"""
CLI for PDF RAG System.
Run: python cli.py
"""

from pathlib import Path
from typing import Optional
from rag_system import RAGSystem


class CLI:
    """Command-line interface for the RAG system."""

    def __init__(self):
        self.rag: Optional[RAGSystem] = None

    def initialize(self) -> bool:
        """Start up the RAG system."""
        print("\n" + "=" * 50)
        print("  PDF RAG System")
        print("=" * 50)

        print("\n[INFO] Starting up...")

        try:
            self.rag = RAGSystem()
            stats = self.rag.get_stats()

            if stats["total_documents"] > 0:
                print(f"[INFO] Loaded {stats['total_documents']} document(s)")
            else:
                print("[INFO] No documents yet. Use 'upload <path>' to add PDFs.")

            print(f"[INFO] Model: {self.rag.llm_model}")
            print("[INFO] Ready!")
            return True

        except Exception as e:
            print(f"[ERROR] {e}")
            print("\nCheck:")
            print("  1. .env file has GROQ_API_KEY")
            print("  2. Run: pip install -r requirements.txt")
            return False

    def show_help(self):
        """Show available commands."""
        print("""
COMMANDS:
  ask <question>    Ask about your documents
  debug <question>  Show retrieved chunks (for debugging)
  docs              Show uploaded documents
  upload <path>     Upload PDF or folder
  model             List available LLM models
  model <name>      Switch to a different model
  clear             Remove all documents
  help              Show this help
  exit              Quit

EXAMPLES:
  > upload ./data                 (create K.B.)
  > docs
  > ask <your question>
  > model                         (list models)
  > model llama-3.3-70b-versatile (e.g., switch model)
""")

    def show_docs(self):
        """Show document stats."""
        if not self.rag:
            return

        stats = self.rag.get_stats()

        print("\n" + "-" * 40)
        if stats["total_documents"] == 0:
            print("No documents uploaded.")
            return

        print(f"Documents: {stats['total_documents']}")
        print(f"Chunks: {stats['total_chunks']}")

        for doc in stats["documents"]:
            print(f"  - {doc['filename']}: {doc['chunks']} chunks, {doc['tables']} tables")

    def upload(self, path: str):
        """Upload PDFs."""
        if not self.rag:
            return

        path = Path(path)
        if not path.exists():
            print(f"[ERROR] Path not found: {path}")
            return

        print(f"[INFO] Processing: {path}")

        try:
            result = self.rag.upload(str(path))

            if result["files_processed"] == 0:
                print("[WARNING] No PDFs found.")
                return

            print(f"[OK] Uploaded {result['files_processed']} file(s), {result['chunks_created']} chunks")

            for filename, stats in result["file_stats"].items():
                if "error" in stats:
                    print(f"  - {filename}: ERROR - {stats['error']}")
                else:
                    print(f"  - {filename}: {stats['chunks']} chunks, {stats['tables']} tables")

        except Exception as e:
            print(f"[ERROR] {e}")

    def ask(self, question: str):
        """Ask a question."""
        if not self.rag or not question.strip():
            return

        print(f"\n[Q] {question}")
        print("-" * 40)

        try:
            result = self.rag.query(question)
            print(f"\n{result['answer']}")

            if result["sources"]:
                print("\n[Sources]")
                for src in result["sources"]:
                    print(f"  - {src['file']} (Page {src['page']})")

        except Exception as e:
            print(f"[ERROR] {e}")

    def clear(self):
        """Clear all documents."""
        if not self.rag:
            return

        stats = self.rag.get_stats()
        if stats["total_documents"] == 0:
            print("[INFO] Nothing to clear.")
            return

        confirm = input(f"Remove {stats['total_documents']} document(s)? (y/N): ")
        if confirm.lower() == 'y':
            self.rag.clear()
            print("[OK] Cleared.")
        else:
            print("[INFO] Cancelled.")

    def debug(self, question: str):
        """Debug: show what chunks are retrieved."""
        if not self.rag:
            return
        self.rag.debug_search(question)

    def run(self):
        """Main loop."""
        if not self.initialize():
            return

        self.show_help()

        while True:
            try:
                user_input = input("\n> ").strip()
                if not user_input:
                    continue

                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                if cmd in ["exit", "quit", "q"]:
                    print("Bye!")
                    break
                elif cmd in ["help", "h", "?"]:
                    self.show_help()
                elif cmd == "docs":
                    self.show_docs()
                elif cmd == "upload":
                    if args:
                        self.upload(args)
                    else:
                        print("[ERROR] Usage: upload <path>")
                elif cmd == "clear":
                    self.clear()
                elif cmd == "ask":
                    if args:
                        self.ask(args)
                    else:
                        print("[ERROR] Usage: ask <question>")
                elif cmd == "debug":
                    if args:
                        self.debug(args)
                    else:
                        print("[ERROR] Usage: debug <question>")
                elif cmd == "model":
                    if args:
                        self.rag.set_model(args)
                    else:
                        self.rag.list_models()
                else:
                    self.ask(user_input)

            except KeyboardInterrupt:
                print("\nBye!")
                break
            except EOFError:
                break


if __name__ == "__main__":
    CLI().run()
