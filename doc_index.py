"""
Document Index Module
=====================
Scans tests/pdfs/ for all PDF documents, checks results/ for existing
tree structures, auto-generates missing trees, and builds a master index
with full tree summaries for LLM-based document selection.
"""

import json
import os
import glob

from pageindex import page_index_main
from pageindex.utils import ConfigLoader


# Default directories
PDF_DIR = os.path.join(os.path.dirname(__file__), 'tests', 'pdfs')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')


def get_tree_path(pdf_path):
    """Return the expected tree JSON path for a given PDF."""
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    return os.path.join(RESULTS_DIR, f'{pdf_name}_structure.json')


def generate_tree(pdf_path, model=None):
    """Generate a tree structure for a PDF and save it to results/."""
    opt = ConfigLoader().load({
        'model': model,
        'if_add_node_summary': 'yes',
        'if_add_node_id': 'yes',
    } if model else {
        'if_add_node_summary': 'yes',
        'if_add_node_id': 'yes',
    })
    if model:
        opt.model = model

    result = page_index_main(pdf_path, opt)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tree_path = get_tree_path(pdf_path)
    with open(tree_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return tree_path, result


def get_tree_summary(tree):
    """
    Extract a full tree summary for document selection.
    Returns the hierarchical node titles + summaries (no full text).
    """
    structure = tree.get('structure', tree) if isinstance(tree, dict) else tree

    def _summarize(node, depth=0):
        lines = []
        if isinstance(node, dict):
            indent = "  " * depth
            title = node.get('title', 'Untitled')
            summary = node.get('summary', '')
            pages = ""
            if node.get('start_index') and node.get('end_index'):
                pages = f" (pp. {node['start_index']}-{node['end_index']})"
            line = f"{indent}- {title}{pages}"
            if summary:
                line += f": {summary}"
            lines.append(line)
            if 'nodes' in node and node['nodes']:
                for child in node['nodes']:
                    lines.extend(_summarize(child, depth + 1))
        elif isinstance(node, list):
            for item in node:
                lines.extend(_summarize(item, depth))
        return lines

    return "\n".join(_summarize(structure))


def get_lightweight_summary(tree):
    """
    Extract a lightweight summary for document selection.
    Returns ONLY doc description + top-level section titles and summaries.
    This is much cheaper than full tree summaries — typically 5-10x fewer tokens.
    """
    lines = []

    # Include doc description if available
    doc_desc = tree.get('doc_description', '')
    if doc_desc:
        lines.append(f"Description: {doc_desc}")

    # Only top-level nodes (depth 0) — titles + summaries, no children
    structure = tree.get('structure', tree) if isinstance(tree, dict) else tree

    def _top_level(nodes):
        if isinstance(nodes, list):
            for node in nodes:
                _top_level(node)
        elif isinstance(nodes, dict):
            title = nodes.get('title', 'Untitled')
            summary = nodes.get('summary', '')
            pages = ""
            if nodes.get('start_index') and nodes.get('end_index'):
                pages = f" (pp. {nodes['start_index']}-{nodes['end_index']})"
            line = f"- {title}{pages}"
            if summary:
                line += f": {summary}"
            lines.append(line)
            # Do NOT recurse into child nodes

    _top_level(structure)
    return "\n".join(lines)


def build_index(pdf_dir=None, results_dir=None, auto_generate=True, model=None, verbose=True):
    """
    Scan PDF directory and build a document index.

    Args:
        pdf_dir: Directory containing PDFs (default: tests/pdfs/)
        results_dir: Directory containing tree JSONs (default: results/)
        auto_generate: If True, generate trees for PDFs that don't have one
        model: LLM model to use for tree generation
        verbose: Print progress

    Returns:
        List of dicts with keys:
            - pdf_path: absolute path to PDF
            - tree_path: absolute path to tree JSON
            - doc_name: document name from tree or filename
            - tree_summary: full hierarchical summary text
            - tree: loaded tree dict
            - node_count: number of nodes
    """
    pdf_dir = pdf_dir or PDF_DIR
    results_dir = results_dir or RESULTS_DIR

    if not os.path.isdir(pdf_dir):
        if verbose:
            print(f"  WARNING: PDF directory not found: {pdf_dir}")
        return []

    # Find all PDFs
    pdfs = sorted(glob.glob(os.path.join(pdf_dir, '*.pdf')))
    if not pdfs:
        if verbose:
            print(f"  No PDFs found in: {pdf_dir}")
        return []

    if verbose:
        print(f"  Found {len(pdfs)} PDF(s) in {pdf_dir}")

    index = []
    for pdf_path in pdfs:
        pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
        tree_path = os.path.join(results_dir, f'{pdf_name}_structure.json')

        # Check if tree exists
        if os.path.isfile(tree_path):
            if verbose:
                print(f"    [exists] {pdf_name}")
            with open(tree_path, 'r', encoding='utf-8') as f:
                tree = json.load(f)
        elif auto_generate:
            if verbose:
                print(f"    [generating] {pdf_name}...")
            tree_path, tree = generate_tree(pdf_path, model=model)
            if verbose:
                print(f"    [done] {pdf_name}")
        else:
            if verbose:
                print(f"    [skipped] {pdf_name} (no tree, auto_generate=False)")
            continue

        # Count nodes
        from tree_search import create_node_mapping
        node_map = create_node_mapping(tree)

        entry = {
            'pdf_path': os.path.abspath(pdf_path),
            'tree_path': os.path.abspath(tree_path),
            'doc_name': tree.get('doc_name', pdf_name),
            'tree_summary': get_tree_summary(tree),
            'lightweight_summary': get_lightweight_summary(tree),
            'tree': tree,
            'node_count': len(node_map),
        }
        index.append(entry)

    if verbose:
        print(f"  Index built: {len(index)} document(s) ready\n")

    return index


def list_indexed_documents(pdf_dir=None, results_dir=None):
    """
    Quick listing of documents — shows which have trees and which don't.
    Does NOT auto-generate. Fast operation.
    """
    pdf_dir = pdf_dir or PDF_DIR
    results_dir = results_dir or RESULTS_DIR

    if not os.path.isdir(pdf_dir):
        print(f"  No PDF directory: {pdf_dir}")
        return

    pdfs = sorted(glob.glob(os.path.join(pdf_dir, '*.pdf')))
    print(f"\n  Documents in {pdf_dir}:")
    print(f"  {'─' * 60}")

    for pdf_path in pdfs:
        pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
        tree_path = os.path.join(results_dir, f'{pdf_name}_structure.json')
        has_tree = os.path.isfile(tree_path)

        if has_tree:
            with open(tree_path, 'r', encoding='utf-8') as f:
                tree = json.load(f)
            from tree_search import create_node_mapping
            node_count = len(create_node_mapping(tree))
            print(f"  ✓ {pdf_name} ({node_count} nodes)")
        else:
            print(f"  ✗ {pdf_name} (no tree — will auto-generate on first query)")

    print()
