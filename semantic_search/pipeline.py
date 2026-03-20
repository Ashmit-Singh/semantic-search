import time
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from .embedder import Embedder
from .indexer import FAISSIndex, Chunk
from .chunker import Chunker


@dataclass
class SearchResult:
    chunk_id: int
    text: str
    source: str
    score: float
    rank: int


@dataclass
class SearchResponse:
    query: str
    results: List[SearchResult]
    total_results: int
    latency_ms: float
    index_size: int
    withheld: bool  # True if results were withheld due to low confidence

    def to_dict(self):
        return {
            'query': self.query,
            'results': [
                {'rank': r.rank, 'score': round(r.score, 4),
                 'text': r.text, 'source': r.source, 'chunk_id': r.chunk_id}
                for r in self.results
            ],
            'total_results': self.total_results,
            'latency_ms': round(self.latency_ms, 2),
            'index_size': self.index_size,
            'withheld': self.withheld,
        }


class SemanticSearchPipeline:
    """
    End-to-end semantic search pipeline.

    Offline: chunk documents -> embed -> build FAISS index
    Online:  embed query -> FAISS search -> threshold filter -> ranked results

    Sub-10ms retrieval on a 10k-chunk corpus with flat FAISS index.
    Results below min_score are withheld rather than silently returned.
    """

    def __init__(
        self,
        model_name='all-MiniLM-L6-v2',
        max_tokens=512,
        k=5,
        min_score=0.25,
        device=None,
    ):
        self.k = k
        self.min_score = min_score
        self.embedder = Embedder(model_name=model_name, device=device)
        self.chunker = Chunker(max_tokens=max_tokens)
        self.index: Optional[FAISSIndex] = None

    def build(self, documents, show_progress=False):
        """
        Build the search index from a list of (text, source) tuples.

        Args:
            documents: list of (text, source) tuples
            show_progress: show embedding progress bar

        Returns:
            self (for chaining)
        """
        if not documents:
            raise ValueError('documents list is empty')

        # Chunk
        chunks = self.chunker.chunk_documents(documents)
        if not chunks:
            raise ValueError('No chunks produced from documents')

        # Embed
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed(
            texts, normalize=True,
            show_progress=show_progress
        )

        # Index
        self.index = FAISSIndex(dim=embeddings.shape[1])
        self.index.add(chunks, embeddings)

        return self

    def search(self, query):
        """
        Search for the query string.

        Args:
            query: str

        Returns:
            SearchResponse
        """
        if self.index is None:
            raise RuntimeError('Index not built. Call build() first.')
        if not query or not query.strip():
            raise ValueError('Query is empty')

        t0 = time.perf_counter()

        query_vec = self.embedder.embed_one(query.strip(), normalize=True)
        raw = self.index.search(query_vec, k=self.k, min_score=self.min_score)

        latency_ms = (time.perf_counter() - t0) * 1000

        results = [
            SearchResult(
                chunk_id=chunk.id,
                text=chunk.text,
                source=chunk.source,
                score=score,
                rank=i + 1,
            )
            for i, (chunk, score) in enumerate(raw)
        ]

        # Withheld: all results were below min_score
        withheld = len(results) == 0 and self.index.size > 0

        return SearchResponse(
            query=query,
            results=results,
            total_results=len(results),
            latency_ms=latency_ms,
            index_size=self.index.size,
            withheld=withheld,
        )

    def save(self, path):
        if self.index is None:
            raise RuntimeError('Nothing to save — index not built.')
        self.index.save(path)

    @classmethod
    def load(cls, path, **kwargs):
        inst = cls(**kwargs)
        inst.index = FAISSIndex.load(path)
        return inst

    @property
    def index_size(self):
        return self.index.size if self.index else 0
