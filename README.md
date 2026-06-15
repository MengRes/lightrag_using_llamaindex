# LightRAG

A [LightRAG](https://arxiv.org/abs/2410.05779) knowledge-graph RAG pipeline built with LlamaIndex. Project structure follows the companion `graphrag` implementation.

## Features

- **Full pipeline**: document loading → chunking → entity/relation extraction → **LLM merge** → **synonym deduplication** → keyword generation → graph indexing → embedding cache → persistence
- **Dual-level retrieval**: five query modes — Local (entity-level), Global (relation-level), Hybrid, Mix, and Naive
- **Structured logging**: each step writes JSONL records; inspect with `python main.py logs`

## Setup

```bash
conda activate llm
pip install -r requirements.txt
```

Configure your API key using one of:

- `openai_key.txt` in the project root (gitignored)
- `OPENAI_API_KEY` in `.env`
- `OPENAI_API_KEY` environment variable

## Usage

```bash
# List pipeline steps
python main.py steps

# Build the index (reads from data/ by default)
python main.py build

# Query (default: mix mode)
python main.py query "What products does NovaMind Labs offer?"

# Specify a query mode
python main.py query "What are the main themes across all documents?" --mode global
python main.py query "Who is the CEO?" --mode local
python main.py query "Summarize cybersecurity incidents" --mode mix
python main.py query "What is GraphRAG?" --mode naive

# Inspect logs
python main.py logs --step chunking
python main.py logs --step query --event hybrid_retrieval

# Visualize the knowledge graph
python main.py visualize
python main.py visualize --format png --color-by component
```

## Project layout

```
lightrag/
├── main.py              # CLI entry point
├── config.yaml          # Configuration
├── data/                # Source documents
├── logs/                # JSONL logs
├── output/              # Index and graph artifacts
│   └── viz/             # Knowledge graph HTML/PNG
└── src/
    ├── pipeline.py      # Pipeline orchestration
    ├── logger.py        # Structured logging
    ├── config.py        # Config loading
    ├── extractors/      # Entity/relation extraction
    ├── merge/           # Entity/relation merge + keyword generation
    ├── stores/          # Graph storage
    ├── query_engine/    # Five query modes
    └── visualization/   # Entity/relation graph visualization
```

## LightRAG vs GraphRAG

| Feature | LightRAG | GraphRAG |
|---------|----------|----------|
| Community detection | No | Hierarchical Leiden clustering |
| Retrieval | Dual-level keywords (entities + relations) | Local (entity neighborhood) + Global (community summary map-reduce) |
| Query modes | naive / local / global / hybrid / mix | local / global / auto |
| Merge & dedup | LLM entity/relation merge (before dedup) + embedding-based synonym dedup | Embedding-based entity dedup |
| Default query mode | mix (graph + vector) | hybrid / auto |
