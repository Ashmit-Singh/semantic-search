# Semantic Search

[![Python](https://img.shields.io/badge/python-3.8+-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()
[![CI](https://github.com/Ashmit-Singh/semantic-search/actions/workflows/ci.yml/badge.svg)]()

**FAISS + Sentence Transformers semantic search with a Flask REST API.**

Sub-10ms retrieval over a 10k-chunk corpus. Results below a confidence
threshold are withheld rather than silently returned — the system knows
when it doesn't know.

## The Problem

Keyword search fails at the boundary between a query's words and its meaning.
"Model won't converge" and "training instability" are the same problem — a
keyword index treats them as unrelated. Semantic search closes that gap by
operating in embedding space rather than token space.

## Install

```bash
pip install semantic-search-pipeline
```

## Usage

```python
from semantic_search import SemanticSearchPipeline

pipeline = SemanticSearchPipeline(k=5, min_score=0.25)

# Build index from documents
pipeline.build([
    ("Machine learning is a subfield of AI.", "ml_intro.txt"),
    ("FAISS enables fast similarity search.", "faiss_docs.txt"),
    ("Gradient descent optimizes neural networks.", "backprop.txt"),
])

# Search
response = pipeline.search("how does AI learn?")
print(response.latency_ms, "ms")
for r in response.results:
    print(r.rank, r.score, r.text[:60])

# Save and reload index
pipeline.save("my_index")
pipeline = SemanticSearchPipeline.load("my_index")
```

## Flask API

```bash
INDEX_PATH=my_index python -m semantic_search.app
```

```bash
# Build index
curl -X POST http://localhost:5000/index \
  -H "Content-Type: application/json" \
  -d '{"documents": [{"text": "Some text.", "source": "doc1"}]}'

# Search
curl -X POST http://localhost:5000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "your question here", "k": 5}'

# Health check
curl http://localhost:5000/health
```

## Architecture

```
Documents
  -> Chunker (paragraph-boundary split, 512-token hard cap)
  -> Embedder (all-MiniLM-L6-v2, normalized 384-dim vectors)
  -> FAISSIndex (flat inner-product index, exact search)

Query
  -> Embedder (same model, normalized)
  -> FAISS search (k nearest neighbours)
  -> Threshold filter (min_score — withheld below threshold)
  -> Ranked SearchResponse (latency_ms, score, text, source)
```

## Why flat FAISS?

For corpora up to ~100k chunks, flat exact search is fast enough (<10ms)
and avoids the accuracy loss from IVF/HNSW approximate methods. At this
scale, the index fits comfortably in memory and the search is exact.

## Key design decisions

**Minimum similarity threshold:** Cosine similarity is not truth — it is a
proxy for semantic overlap in a particular embedding space. Results below
`min_score` are withheld entirely rather than passed downstream with low
confidence. The system reports `withheld: true` so callers know why they
got no results.

**Paragraph-boundary chunking:** Fixed-size character splits cut sentences
mid-thought. Paragraph boundaries preserve semantic coherence per chunk,
which directly affects retrieval quality.

## License

MIT
