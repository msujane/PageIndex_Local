"""Query documents using reasoning-based tree search retrieval.

Supports two modes:
  - Single-doc:  python ask.py report.pdf -q "What is the revenue?"
  - Multi-doc:   python ask.py -q "What is the revenue?"
                 (auto-selects from all docs in tests/pdfs/)
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv
load_dotenv()

from tree_search import query_document, query_multi_document, load_tree, create_node_mapping
from doc_index import build_index, list_indexed_documents
from pageindex.utils import ConfigLoader


def interactive_single(tree_path, pdf_path, model):
    """Interactive Q&A loop — ask multiple questions about a single document."""
    tree = load_tree(tree_path)
    node_map = create_node_mapping(tree)

    print(f"\n{'=' * 60}")
    print(f"  PageIndex Local - Single Document Q&A")
    print(f"{'=' * 60}")
    print(f"  Document:  {tree.get('doc_name', os.path.basename(pdf_path))}")
    print(f"  Nodes:     {len(node_map)}")
    print(f"  Model:     {model}")
    print(f"  Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("  Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not query:
            continue
        if query.lower() in ('quit', 'exit', 'q'):
            print("  Goodbye!")
            break

        result = query_document(query, tree_path, pdf_path, model=model, verbose=True)


def interactive_multi(doc_index, model):
    """Interactive Q&A loop — queries search across all indexed documents."""
    print(f"\n{'=' * 60}")
    print(f"  PageIndex Local - Multi-Document Q&A")
    print(f"{'=' * 60}")
    print(f"  Documents: {len(doc_index)}")
    for i, doc in enumerate(doc_index):
        print(f"    {i + 1}. {doc['doc_name']} ({doc['node_count']} nodes)")
    print(f"  Model:     {model}")
    print(f"  Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("  Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not query:
            continue
        if query.lower() in ('quit', 'exit', 'q'):
            print("  Goodbye!")
            break

        result = query_multi_document(query, doc_index, model=model, verbose=True)


def main():
    parser = argparse.ArgumentParser(
        description='Query documents using PageIndex reasoning-based tree search',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  Multi-document (no PDF specified — searches across all docs):
    python ask.py -q "What are the key conclusions?"
    python ask.py                         # interactive mode

  Single-document (PDF specified — searches only that doc):
    python ask.py report.pdf -q "What is the revenue?"
    python ask.py report.pdf              # interactive single-doc mode

  Utilities:
    python ask.py --list                  # show all indexed documents
    python ask.py --index                 # build/refresh document index

  Options:
    --tree results/report_structure.json  # use pre-generated tree (single-doc)
    --model azure/my-deployment           # override LLM model
    --output answer.json                  # save result to JSON file
    --pdf-dir path/to/pdfs                # custom PDF directory
        """
    )

    parser.add_argument('pdf', type=str, nargs='?', default=None,
                        help='Path to a specific PDF (omit for multi-doc mode)')
    parser.add_argument('-q', '--query', type=str, default=None,
                        help='Question to ask (omit for interactive mode)')
    parser.add_argument('--tree', type=str, default=None,
                        help='Path to pre-generated tree JSON (single-doc mode)')
    parser.add_argument('--model', type=str, default=None,
                        help='Override the LLM model')
    parser.add_argument('--output', type=str, default=None,
                        help='Save result to JSON file')
    parser.add_argument('--pdf-dir', type=str, default=None,
                        help='Custom PDF directory (default: tests/pdfs/)')
    parser.add_argument('--list', action='store_true',
                        help='List all documents and their indexing status')
    parser.add_argument('--index', action='store_true',
                        help='Build/refresh the document index (generate missing trees)')

    args = parser.parse_args()

    # Load config
    user_opt = {}
    if args.model:
        user_opt['model'] = args.model
    opt = ConfigLoader().load(user_opt if user_opt else None)
    model = opt.model

    # ── Utility commands ──
    if args.list:
        list_indexed_documents(pdf_dir=args.pdf_dir)
        return

    if args.index:
        print(f"\n  Building document index...")
        doc_idx = build_index(pdf_dir=args.pdf_dir, auto_generate=True, model=model, verbose=True)
        print(f"  Done! {len(doc_idx)} document(s) indexed.")
        return

    # ── Single-document mode ──
    if args.pdf:
        if not os.path.isfile(args.pdf):
            print(f"ERROR: PDF not found: {args.pdf}")
            sys.exit(1)

        # Find or generate tree
        tree_path = args.tree
        if not tree_path:
            pdf_name = os.path.splitext(os.path.basename(args.pdf))[0]
            auto_path = os.path.join('results', f'{pdf_name}_structure.json')
            if os.path.isfile(auto_path):
                tree_path = auto_path
                print(f"  Using existing tree: {tree_path}")
            else:
                print(f"  No tree found. Generating tree structure first...")
                from pageindex import page_index_main
                tree_opt = ConfigLoader().load({
                    'model': model,
                    'if_add_node_summary': 'yes',
                    'if_add_node_id': 'yes',
                })
                result = page_index_main(args.pdf, tree_opt)
                os.makedirs('results', exist_ok=True)
                tree_path = auto_path
                with open(tree_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"  Tree saved to: {tree_path}")

        if not os.path.isfile(tree_path):
            print(f"ERROR: Tree file not found: {tree_path}")
            sys.exit(1)

        # Run single-doc query or interactive
        if args.query:
            print(f"\n{'=' * 60}")
            print(f"  PageIndex Local - Single Document Q&A")
            print(f"{'=' * 60}")
            result = query_document(args.query, tree_path, args.pdf, model=model, verbose=True)
            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"  Result saved to: {args.output}")
        else:
            interactive_single(tree_path, args.pdf, model)
        return

    # ── Multi-document mode ──
    print(f"\n  Building document index (auto-generating missing trees)...")
    doc_idx = build_index(
        pdf_dir=args.pdf_dir,
        auto_generate=True,
        model=model,
        verbose=True,
    )

    if not doc_idx:
        print("ERROR: No documents indexed. Add PDFs to tests/pdfs/ and try again.")
        sys.exit(1)

    if args.query:
        result = query_multi_document(args.query, doc_idx, model=model, verbose=True)
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"  Result saved to: {args.output}")
    else:
        interactive_multi(doc_idx, model)


if __name__ == "__main__":
    main()
