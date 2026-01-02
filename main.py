#!/usr/bin/env python3
"""
FirstAidQA RAG Service - Entry Point
===================================

Run the FirstAidQA RAG service from the command line.

Usage:
    python main.py index --recreate
    python main.py query "How to treat a burn?"
    python main.py query "CPR steps" --with-llm  # claude model
    python main.py query "CPR steps" --with-groq # groq model
    python main.py info
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from firstaid_rag.cli import main

if __name__ == "__main__":
    main()
