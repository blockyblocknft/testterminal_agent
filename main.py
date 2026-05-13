"""
CLI entry point for the RAG agent.

Commands:
    python main.py ingest <file_or_folder>   -- load documents into ChromaDB
    python main.py query  "<question>"       -- one-shot question
    python main.py chat                      -- interactive chat loop
"""

import argparse
import sys

from ingest import ingest
from agent import ask, build_chain


def cmd_ingest(args):
    count = ingest(args.path)
    print(f"Ingested {count} chunks from '{args.path}'")


def cmd_query(args):
    result = ask(args.question)
    print(f"\nAnswer:\n{result['answer']}\n")
    if result["sources"]:
        print("Sources:")
        for src in result["sources"]:
            print(f"  - {src}")


def cmd_chat(_args):
    print("RAG Agent — interactive mode. Type 'exit' or Ctrl-C to quit.\n")
    chain = build_chain()
    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        result = ask(question, chain=chain)
        print(f"\nAgent: {result['answer']}\n")
        if result["sources"]:
            print("  [Sources: " + ", ".join(str(s) for s in result["sources"]) + "]\n")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Agent — ingest PDFs and query with Claude"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a PDF/text file or folder")
    p_ingest.add_argument("path", help="File or folder to ingest")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a single question")
    p_query.add_argument("question", help="Question to answer")
    p_query.set_defaults(func=cmd_query)

    p_chat = sub.add_parser("chat", help="Start interactive chat loop")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
