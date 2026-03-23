# PageIndex Local

Local document tree generation using the [PageIndex](https://github.com/VectifyAI/PageIndex) open-source framework with your own Azure OpenAI deployment.

## Setup

```bash
# Create & activate venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Configure .env with your Azure OpenAI credentials
# (AZURE_API_KEY, AZURE_API_BASE, AZURE_API_VERSION)

# Test connection
python test_connection.py
```

## Usage

```bash
# Basic tree generation
python generate_tree.py document.pdf

# With summaries
python generate_tree.py document.pdf --with-summaries

# Full output (summaries + text + description)
python generate_tree.py document.pdf --full

# Markdown input
python generate_tree.py notes.md --markdown

# Override model
python generate_tree.py document.pdf --model azure/my-other-deployment
```

Output is saved to `./results/<filename>_structure.json`.

## Configuration

- **Model & defaults**: `pageindex/config.yaml`
- **Azure credentials**: `.env`

## How It Works

PageIndex transforms PDFs into hierarchical tree structures (like a smart table of contents) using LLM reasoning — no vector databases or chunking required. The process:

1. Detect and extract table of contents from the PDF
2. Build a hierarchical tree structure with page ranges
3. Verify and fix section-to-page mappings using LLM
4. Optionally generate summaries for each node

All LLM calls route through your own Azure OpenAI endpoint via [LiteLLM](https://github.com/BerriAI/litellm).
