"""Generate PageIndex tree structures from PDF/Markdown using your own LLM."""

import argparse
import json
import os
import sys
import time

# Load .env BEFORE importing pageindex (which calls load_dotenv internally too)
from dotenv import load_dotenv
load_dotenv()

from pageindex import page_index_main
from pageindex.page_index_md import md_to_tree
from pageindex.utils import ConfigLoader


def validate_env():
    """Check that required environment variables are set."""
    api_key = os.getenv("AZURE_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("CHATGPT_API_KEY")
    if not api_key:
        print("ERROR: No API key found.")
        print("Set AZURE_API_KEY in your .env file or as an environment variable.")
        sys.exit(1)

    api_base = os.getenv("AZURE_API_BASE") or os.getenv("OPENAI_API_BASE")
    if api_base:
        print(f"  Endpoint: {api_base}")
    
    return True


def process_pdf(pdf_path, opt):
    """Generate a PageIndex tree structure from a PDF file."""
    if not os.path.isfile(pdf_path):
        print(f"ERROR: File not found: {pdf_path}")
        sys.exit(1)
    if not pdf_path.lower().endswith('.pdf'):
        print(f"ERROR: File must be a PDF: {pdf_path}")
        sys.exit(1)

    print(f"\n  Processing: {os.path.basename(pdf_path)}")
    print(f"  Model:      {opt.model}")
    print(f"  Summaries:  {opt.if_add_node_summary}")
    print(f"  Node text:  {opt.if_add_node_text}")
    print(f"  Node IDs:   {opt.if_add_node_id}")
    print(f"  Doc desc:   {opt.if_add_doc_description}")
    print()

    start_time = time.time()
    result = page_index_main(pdf_path, opt)
    elapsed = time.time() - start_time

    # Save output
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    output_dir = './results'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'{pdf_name}_structure.json')

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n  Done in {elapsed:.1f}s")
    print(f"  Tree saved to: {output_file}")
    
    # Print a summary of the tree
    print_tree_summary(result)
    return result


def process_markdown(md_path, opt):
    """Generate a PageIndex tree structure from a Markdown file."""
    import asyncio

    if not os.path.isfile(md_path):
        print(f"ERROR: File not found: {md_path}")
        sys.exit(1)

    print(f"\n  Processing: {os.path.basename(md_path)}")
    print(f"  Model:      {opt.model}")
    print()

    start_time = time.time()
    result = asyncio.run(md_to_tree(
        md_path=md_path,
        if_thinning=False,
        min_token_threshold=5000,
        if_add_node_summary=opt.if_add_node_summary,
        summary_token_threshold=200,
        model=opt.model,
        if_add_doc_description=opt.if_add_doc_description,
        if_add_node_text=opt.if_add_node_text,
        if_add_node_id=opt.if_add_node_id,
    ))
    elapsed = time.time() - start_time

    md_name = os.path.splitext(os.path.basename(md_path))[0]
    output_dir = './results'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'{md_name}_structure.json')

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n  Done in {elapsed:.1f}s")
    print(f"  Tree saved to: {output_file}")
    
    print_tree_summary(result)
    return result


def print_tree_summary(result):
    """Print a readable summary of the generated tree."""
    print("\n" + "=" * 60)
    print("  GENERATED TREE STRUCTURE")
    print("=" * 60)

    structure = result.get('structure', result) if isinstance(result, dict) else result

    def count_nodes(tree):
        count = 0
        if isinstance(tree, list):
            for node in tree:
                count += 1
                if 'nodes' in node:
                    count += count_nodes(node['nodes'])
        elif isinstance(tree, dict):
            count = 1
            if 'nodes' in tree:
                count += count_nodes(tree['nodes'])
        return count

    def print_tree(tree, indent=0):
        nodes = tree if isinstance(tree, list) else [tree]
        for node in nodes:
            prefix = "  " * indent + ("├─ " if indent > 0 else "")
            title = node.get('title', 'Untitled')
            pages = ""
            if 'start_index' in node and 'end_index' in node:
                pages = f" (pp. {node['start_index']}-{node['end_index']})"
            print(f"  {prefix}{title}{pages}")
            if 'nodes' in node and node['nodes']:
                print_tree(node['nodes'], indent + 1)

    if isinstance(result, dict) and 'doc_name' in result:
        print(f"\n  Document: {result['doc_name']}")
    if isinstance(result, dict) and 'doc_description' in result:
        print(f"  Description: {result['doc_description']}")

    total = count_nodes(structure)
    print(f"  Total nodes: {total}\n")
    print_tree(structure)
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Generate PageIndex tree structures from documents using your own LLM',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_tree.py report.pdf
  python generate_tree.py report.pdf --with-summaries
  python generate_tree.py report.pdf --full
  python generate_tree.py notes.md --markdown
  python generate_tree.py report.pdf --model openai/gpt-4o
        """
    )
    
    parser.add_argument('file', type=str, help='Path to the PDF or Markdown file')
    parser.add_argument('--markdown', action='store_true', help='Treat input as Markdown instead of PDF')
    parser.add_argument('--model', type=str, default=None, help='Override the model (e.g., openai/gpt-4o, azure/my-deployment)')
    
    # Presets
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument('--with-summaries', action='store_true', help='Include node summaries')
    preset.add_argument('--with-text', action='store_true', help='Include node text content')
    preset.add_argument('--full', action='store_true', help='Include summaries, text, doc description, and node IDs')

    # Fine-grained control
    parser.add_argument('--if-add-node-id', type=str, choices=['yes', 'no'], default=None)
    parser.add_argument('--if-add-node-summary', type=str, choices=['yes', 'no'], default=None)
    parser.add_argument('--if-add-doc-description', type=str, choices=['yes', 'no'], default=None)
    parser.add_argument('--if-add-node-text', type=str, choices=['yes', 'no'], default=None)

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  PageIndex Local - Document Tree Generator")
    print("=" * 60)

    # Validate environment
    validate_env()

    # Build config
    user_opt = {}
    if args.model:
        user_opt['model'] = args.model

    # Apply presets
    if args.full:
        user_opt.setdefault('if_add_node_id', 'yes')
        user_opt.setdefault('if_add_node_summary', 'yes')
        user_opt.setdefault('if_add_doc_description', 'yes')
        user_opt.setdefault('if_add_node_text', 'yes')
    elif args.with_summaries:
        user_opt.setdefault('if_add_node_summary', 'yes')
        user_opt.setdefault('if_add_doc_description', 'yes')
    elif args.with_text:
        user_opt.setdefault('if_add_node_text', 'yes')

    # Apply fine-grained overrides
    if args.if_add_node_id is not None:
        user_opt['if_add_node_id'] = args.if_add_node_id
    if args.if_add_node_summary is not None:
        user_opt['if_add_node_summary'] = args.if_add_node_summary
    if args.if_add_doc_description is not None:
        user_opt['if_add_doc_description'] = args.if_add_doc_description
    if args.if_add_node_text is not None:
        user_opt['if_add_node_text'] = args.if_add_node_text

    opt = ConfigLoader().load({k: v for k, v in user_opt.items() if v is not None})

    # Process
    if args.markdown or args.file.lower().endswith(('.md', '.markdown')):
        process_markdown(args.file, opt)
    else:
        process_pdf(args.file, opt)


if __name__ == "__main__":
    main()
