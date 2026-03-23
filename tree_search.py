"""
Tree Search & Answer Generation Module
=======================================
Reasoning-based retrieval over PageIndex tree structures.
Supports both single-document and multi-document pipelines.

Single-document pipeline:
  1. LLM Tree Search  — navigate the hierarchy using titles+summaries (no full text)
  2. Context Retrieval — extract text only from relevant nodes (from PDF pages)
  3. Answer Generation — generate answer from focused context

Multi-document pipeline:
  0. Document Index    — scan all PDFs, load/generate trees, build master index
  1. Document Selection— LLM picks 1-3 relevant docs from full tree summaries
  2. Tree Search       — per-doc node selection (same as single-doc step 1)
  3. Context Retrieval — extract text from selected nodes across multiple docs
  4. Answer Generation — answer from combined multi-doc context

This minimizes the LLM context window by only loading relevant sections.
"""

import json
import os
import time
import PyPDF2
from pageindex.utils import (
    llm_completion,
    llm_acompletion,
    extract_json,
    remove_fields,
    structure_to_list,
    get_page_tokens,
    count_tokens,
    ConfigLoader,
)


# ──────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────

def load_tree(json_path):
    """Load a previously generated tree structure JSON."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def create_node_mapping(tree):
    """
    Build a flat dict mapping node_id -> node for quick lookup.
    Works with both list-of-nodes and dict-with-structure formats.
    """
    mapping = {}
    structure = tree.get('structure', tree) if isinstance(tree, dict) else tree

    def _walk(nodes):
        if isinstance(nodes, list):
            for node in nodes:
                _walk(node)
        elif isinstance(nodes, dict):
            if 'node_id' in nodes:
                mapping[nodes['node_id']] = nodes
            if 'nodes' in nodes:
                _walk(nodes['nodes'])

    _walk(structure)
    return mapping


def get_tree_for_search(tree):
    """
    Return a lightweight tree with only titles, node_ids, summaries,
    and page ranges — NO full text. This is what the LLM sees for tree search.
    """
    structure = tree.get('structure', tree) if isinstance(tree, dict) else tree
    keep_fields = ['title', 'node_id', 'summary', 'prefix_summary', 'start_index', 'end_index']

    def _clean(node):
        if isinstance(node, dict):
            cleaned = {k: v for k, v in node.items() if k in keep_fields}
            if 'nodes' in node and node['nodes']:
                cleaned['nodes'] = [_clean(child) for child in node['nodes']]
            return cleaned
        elif isinstance(node, list):
            return [_clean(item) for item in node]
        return node

    return _clean(structure)


def get_node_text_from_pdf(pdf_path, start_page, end_page):
    """Extract text for specific page range from the PDF."""
    reader = PyPDF2.PdfReader(pdf_path)
    text = ""
    for page_num in range(start_page - 1, end_page):
        if page_num < len(reader.pages):
            text += reader.pages[page_num].extract_text() or ""
    return text


# ──────────────────────────────────────────────────────────
#  Step 1: LLM Tree Search
# ──────────────────────────────────────────────────────────

def tree_search(query, tree, model=None):
    """
    Use LLM to reason over the tree structure and identify relevant nodes.
    The LLM only sees titles + summaries (minimal context), NOT full text.
    Returns the node_ids and the LLM's reasoning.
    """
    search_tree = get_tree_for_search(tree)

    prompt = f"""You are given a question and a tree structure of a document.
Each node contains a node_id, title, and a summary of that section.
Your task is to find ALL nodes that are likely to contain the answer to the question.

Think step by step:
1. Read the question carefully
2. Examine each node's title and summary
3. Select nodes whose content would help answer the question
4. Prefer leaf nodes (specific sections) over parent nodes when possible
5. Include parent nodes only if their own content (not children) is relevant

Question: {query}

Document tree structure:
{json.dumps(search_tree, indent=2)}

Reply in the following JSON format:
{{
    "thinking": "<Your reasoning about which nodes are relevant and why>",
    "node_list": ["node_id_1", "node_id_2", ...]
}}
Directly return the final JSON structure. Do not output anything else."""

    response = llm_completion(model=model, prompt=prompt)
    result = extract_json(response)

    if not result or 'node_list' not in result:
        # Fallback: try to parse
        return {"thinking": "Failed to parse LLM response", "node_list": [], "raw": response}

    return result


# ──────────────────────────────────────────────────────────
#  Step 2: Context Retrieval
# ──────────────────────────────────────────────────────────

def retrieve_context(node_ids, tree, pdf_path):
    """
    Given a list of node_ids, extract the actual text content from the PDF.
    Only loads pages for the relevant nodes — NOT the entire document.
    Returns a list of {node_id, title, page_range, text} dicts.
    """
    node_map = create_node_mapping(tree)
    retrieved = []

    for node_id in node_ids:
        if node_id not in node_map:
            continue
        node = node_map[node_id]
        start = node.get('start_index')
        end = node.get('end_index')
        if start is None or end is None:
            continue

        text = get_node_text_from_pdf(pdf_path, start, end)
        retrieved.append({
            'node_id': node_id,
            'title': node.get('title', 'Untitled'),
            'page_range': f"pp. {start}-{end}",
            'text': text,
        })

    return retrieved


# ──────────────────────────────────────────────────────────
#  Step 3: Answer Generation
# ──────────────────────────────────────────────────────────

def generate_answer(query, retrieved_context, model=None):
    """
    Generate an answer using ONLY the retrieved context from selected nodes.
    The LLM never sees the full document — only the relevant sections.
    """
    # Build context string with section headers
    context_parts = []
    for ctx in retrieved_context:
        doc_label = f" [{ctx['doc_name']}]" if 'doc_name' in ctx else ""
        context_parts.append(
            f"=== Section: {ctx['title']} ({ctx['page_range']}){doc_label} ===\n{ctx['text']}"
        )
    context_text = "\n\n".join(context_parts)

    prompt = f"""Answer the question based ONLY on the provided context sections from the document.
If the context does not contain enough information, say so explicitly.
Cite the relevant section titles when possible.

Question: {query}

Retrieved Context:
{context_text}

Provide a clear, comprehensive answer based only on the context provided."""

    answer = llm_completion(model=model, prompt=prompt)
    return answer


# ──────────────────────────────────────────────────────────
#  Step 0: Document Selection (Multi-doc)
# ──────────────────────────────────────────────────────────

def select_documents(query, doc_index, model=None):
    """
    Use LLM to select relevant documents from the full index.
    The LLM sees full tree summaries (titles + summaries) for every document
    and picks 1-3 documents most likely to contain the answer.

    Args:
        query: user question
        doc_index: list of dicts from doc_index.build_index()
        model: LLM model

    Returns:
        dict with 'thinking', 'selected_docs' (list of indices into doc_index)
    """
    # Build the document overview for the LLM — use lightweight summaries
    # (only top-level sections, not full tree) to save tokens
    doc_overviews = []
    for i, doc in enumerate(doc_index):
        summary = doc.get('lightweight_summary', doc.get('tree_summary', ''))
        doc_overviews.append(
            f"--- Document {i + 1}: {doc['doc_name']} ({doc['node_count']} sections) ---\n"
            f"{summary}"
        )
    all_overviews = "\n\n".join(doc_overviews)

    prompt = f"""You are given a question and summaries of multiple documents.
Each document shows its top-level sections with titles and summaries.
Your task is to select which document(s) are most likely to contain the answer.

Rules:
1. Select 1 to 3 documents maximum
2. Only select documents that are clearly relevant to the question
3. If only one document is relevant, select only that one
4. Return document numbers (1-based) as shown above

Question: {query}

Available Documents:
{all_overviews}

Reply in the following JSON format:
{{
    "thinking": "<Your reasoning about which documents are relevant and why>",
    "selected_documents": [1, 2]
}}
Directly return the final JSON structure. Do not output anything else."""

    response = llm_completion(model=model, prompt=prompt)
    result = extract_json(response)

    if not result or 'selected_documents' not in result:
        return {"thinking": "Failed to parse LLM response", "selected_documents": [1], "raw": response}

    # Convert 1-based to 0-based indices, validate bounds
    selected = []
    for doc_num in result['selected_documents']:
        idx = doc_num - 1
        if 0 <= idx < len(doc_index):
            selected.append(idx)
    result['selected_indices'] = selected

    return result


# ──────────────────────────────────────────────────────────
#  Full Pipeline — Single Document
# ──────────────────────────────────────────────────────────

def query_document(query, tree_path, pdf_path, model=None, verbose=True):
    """
    Full reasoning-based RAG pipeline:
      1. Load tree structure
      2. LLM tree search (titles+summaries only)
      3. Retrieve text from selected nodes (from PDF)
      4. Generate answer from focused context

    Returns dict with thinking, retrieved nodes, answer, and token stats.
    """
    # Load tree
    tree = load_tree(tree_path)

    if verbose:
        node_map = create_node_mapping(tree)
        print(f"\n  Document: {tree.get('doc_name', 'Unknown')}")
        print(f"  Total nodes: {len(node_map)}")
        print(f"  Query: {query}\n")

    # Step 1: Tree Search
    if verbose:
        print("  [Step 1] LLM Tree Search (reasoning over titles + summaries)...")
    t1_start = time.time()
    search_result = tree_search(query, tree, model=model)
    t1_elapsed = time.time() - t1_start
    node_ids = search_result.get('node_list', [])

    search_tree = get_tree_for_search(tree)
    search_prompt_tokens = count_tokens(json.dumps(search_tree))

    if verbose:
        print(f"  Thinking: {search_result.get('thinking', 'N/A')[:200]}...")
        print(f"  Selected {len(node_ids)} node(s): {node_ids}")
        print(f"  Tree search: {search_prompt_tokens} prompt tokens, {t1_elapsed:.1f}s\n")

    if not node_ids:
        return {
            "query": query,
            "thinking": search_result.get('thinking', ''),
            "retrieved_nodes": [],
            "answer": "No relevant nodes found in the document for this query.",
        }

    # Step 2: Context Retrieval
    if verbose:
        print("  [Step 2] Retrieving text from selected nodes...")
    retrieved = retrieve_context(node_ids, tree, pdf_path)

    total_tokens = sum(count_tokens(ctx['text']) for ctx in retrieved)
    if verbose:
        for ctx in retrieved:
            tokens = count_tokens(ctx['text'])
            print(f"    - {ctx['title']} ({ctx['page_range']}) — {tokens} tokens")
        print(f"  Total context: {total_tokens} tokens (vs full document)\n")

    # Step 3: Answer Generation
    if verbose:
        print("  [Step 3] Generating answer from retrieved context...")
    t3_start = time.time()
    answer = generate_answer(query, retrieved, model=model)
    t3_elapsed = time.time() - t3_start
    answer_tokens = count_tokens(answer)

    total_elapsed = t1_elapsed + t3_elapsed
    total_input_tokens = search_prompt_tokens + total_tokens

    if verbose:
        print(f"\n  {'=' * 56}")
        print(f"  ANSWER")
        print(f"  {'=' * 56}")
        print(f"  {answer}")
        print(f"\n  {'─' * 56}")
        print(f"  STATS")
        print(f"  {'─' * 56}")
        print(f"  Tree search:      {search_prompt_tokens:,} input tokens  |  {t1_elapsed:.1f}s")
        print(f"  Context retrieved: {total_tokens:,} tokens from {len(retrieved)} node(s)")
        print(f"  Answer generation: {total_tokens:,} input tokens  |  {t3_elapsed:.1f}s")
        print(f"  Answer output:     {answer_tokens:,} tokens")
        print(f"  ──────────────────────────────────────")
        print(f"  Total input:       {total_input_tokens:,} tokens")
        print(f"  Total output:      {answer_tokens:,} tokens")
        print(f"  Total time:        {total_elapsed:.1f}s\n")

    return {
        "query": query,
        "thinking": search_result.get('thinking', ''),
        "retrieved_nodes": [
            {"node_id": r['node_id'], "title": r['title'], "page_range": r['page_range']}
            for r in retrieved
        ],
        "context_tokens": total_tokens,
        "answer": answer,
        "stats": {
            "tree_search_input_tokens": search_prompt_tokens,
            "tree_search_time_s": round(t1_elapsed, 1),
            "context_tokens": total_tokens,
            "answer_generation_time_s": round(t3_elapsed, 1),
            "answer_output_tokens": answer_tokens,
            "total_input_tokens": total_input_tokens,
            "total_time_s": round(total_elapsed, 1),
        },
    }


# ──────────────────────────────────────────────────────────
#  Full Pipeline — Multi-Document
# ──────────────────────────────────────────────────────────

def query_multi_document(query, doc_index, model=None, verbose=True):
    """
    Multi-document reasoning-based RAG pipeline:
      0. LLM selects relevant documents from the full index
      1. Per-doc LLM tree search (titles+summaries only)
      2. Context retrieval from selected nodes across all selected docs
      3. Answer generation from combined context

    Args:
        query: user question
        doc_index: list of dicts from doc_index.build_index()
        model: LLM model
        verbose: print progress

    Returns dict with document selection, per-doc retrieval, answer, and stats.
    """
    if verbose:
        print(f"\n  {'=' * 60}")
        print(f"  PageIndex Local - Multi-Document Q&A")
        print(f"  {'=' * 60}")
        print(f"  Documents indexed: {len(doc_index)}")
        for i, doc in enumerate(doc_index):
            print(f"    {i + 1}. {doc['doc_name']} ({doc['node_count']} nodes)")
        print(f"  Query: {query}\n")

    # ── Step 0: Document Selection ──
    if verbose:
        print("  [Step 0] LLM Document Selection (reasoning over all doc summaries)...")
    t0_start = time.time()

    # Build input token count for doc selection (using lightweight summaries)
    all_summaries_text = "\n".join(doc.get('lightweight_summary', doc.get('tree_summary', '')) for doc in doc_index)
    doc_select_input_tokens = count_tokens(all_summaries_text)

    selection = select_documents(query, doc_index, model=model)
    t0_elapsed = time.time() - t0_start
    selected_indices = selection.get('selected_indices', [0])

    if verbose:
        print(f"  Thinking: {selection.get('thinking', 'N/A')[:200]}...")
        selected_names = [doc_index[i]['doc_name'] for i in selected_indices]
        print(f"  Selected {len(selected_indices)} doc(s): {selected_names}")
        print(f"  Doc selection: {doc_select_input_tokens:,} input tokens  |  {t0_elapsed:.1f}s\n")

    # ── Steps 1-2: Per-doc Tree Search + Context Retrieval ──
    all_retrieved = []
    total_search_tokens = 0
    total_search_time = 0.0
    per_doc_results = []

    for idx in selected_indices:
        doc = doc_index[idx]
        tree = doc['tree']
        pdf_path = doc['pdf_path']
        doc_name = doc['doc_name']

        if verbose:
            print(f"  [Step 1] Tree search in: {doc_name}...")

        # Tree search
        t1_start = time.time()
        search_result = tree_search(query, tree, model=model)
        t1_elapsed = time.time() - t1_start
        total_search_time += t1_elapsed
        node_ids = search_result.get('node_list', [])

        search_tree = get_tree_for_search(tree)
        search_tokens = count_tokens(json.dumps(search_tree))
        total_search_tokens += search_tokens

        if verbose:
            print(f"    Thinking: {search_result.get('thinking', 'N/A')[:150]}...")
            print(f"    Selected {len(node_ids)} node(s): {node_ids}")
            print(f"    Tree search: {search_tokens:,} tokens  |  {t1_elapsed:.1f}s")

        if not node_ids:
            if verbose:
                print(f"    No relevant nodes found in {doc_name}\n")
            continue

        # Context retrieval
        if verbose:
            print(f"  [Step 2] Retrieving context from: {doc_name}...")
        retrieved = retrieve_context(node_ids, tree, pdf_path)

        # Tag each context with the source document
        for ctx in retrieved:
            ctx['doc_name'] = doc_name
            ctx['pdf_path'] = pdf_path

        if verbose:
            for ctx in retrieved:
                tokens = count_tokens(ctx['text'])
                print(f"    - {ctx['title']} ({ctx['page_range']}) — {tokens} tokens")

        all_retrieved.extend(retrieved)
        per_doc_results.append({
            'doc_name': doc_name,
            'thinking': search_result.get('thinking', ''),
            'node_ids': node_ids,
            'nodes_retrieved': len(retrieved),
        })
        if verbose:
            print()

    total_context_tokens = sum(count_tokens(ctx['text']) for ctx in all_retrieved)

    if verbose:
        print(f"  Total context: {total_context_tokens:,} tokens from {len(all_retrieved)} node(s) across {len(per_doc_results)} doc(s)\n")

    if not all_retrieved:
        return {
            "query": query,
            "documents_selected": [doc_index[i]['doc_name'] for i in selected_indices],
            "retrieved_nodes": [],
            "answer": "No relevant content found across any of the indexed documents.",
            "stats": {
                "doc_selection_input_tokens": doc_select_input_tokens,
                "doc_selection_time_s": round(t0_elapsed, 1),
                "total_time_s": round(t0_elapsed, 1),
            },
        }

    # ── Step 3: Answer Generation ──
    if verbose:
        print("  [Step 3] Generating answer from combined multi-doc context...")
    t3_start = time.time()
    answer = generate_answer(query, all_retrieved, model=model)
    t3_elapsed = time.time() - t3_start
    answer_tokens = count_tokens(answer)

    total_elapsed = t0_elapsed + total_search_time + t3_elapsed
    total_input_tokens = doc_select_input_tokens + total_search_tokens + total_context_tokens

    if verbose:
        print(f"\n  {'=' * 56}")
        print(f"  ANSWER")
        print(f"  {'=' * 56}")
        print(f"  {answer}")
        print(f"\n  {'─' * 56}")
        print(f"  STATS")
        print(f"  {'─' * 56}")
        print(f"  Doc selection:     {doc_select_input_tokens:,} input tokens  |  {t0_elapsed:.1f}s")
        print(f"  Tree searches:     {total_search_tokens:,} input tokens  |  {total_search_time:.1f}s  ({len(selected_indices)} doc(s))")
        print(f"  Context retrieved:  {total_context_tokens:,} tokens from {len(all_retrieved)} node(s)")
        print(f"  Answer generation: {total_context_tokens:,} input tokens  |  {t3_elapsed:.1f}s")
        print(f"  Answer output:     {answer_tokens:,} tokens")
        print(f"  ──────────────────────────────────────")
        print(f"  Total input:       {total_input_tokens:,} tokens")
        print(f"  Total output:      {answer_tokens:,} tokens")
        print(f"  Total time:        {total_elapsed:.1f}s\n")

    return {
        "query": query,
        "documents_selected": [doc_index[i]['doc_name'] for i in selected_indices],
        "per_doc_results": per_doc_results,
        "retrieved_nodes": [
            {
                "doc_name": r.get('doc_name', ''),
                "node_id": r['node_id'],
                "title": r['title'],
                "page_range": r['page_range'],
            }
            for r in all_retrieved
        ],
        "context_tokens": total_context_tokens,
        "answer": answer,
        "stats": {
            "doc_selection_input_tokens": doc_select_input_tokens,
            "doc_selection_time_s": round(t0_elapsed, 1),
            "tree_search_input_tokens": total_search_tokens,
            "tree_search_time_s": round(total_search_time, 1),
            "context_tokens": total_context_tokens,
            "answer_generation_time_s": round(t3_elapsed, 1),
            "answer_output_tokens": answer_tokens,
            "total_input_tokens": total_input_tokens,
            "total_time_s": round(total_elapsed, 1),
        },
    }
