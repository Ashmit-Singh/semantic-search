import faiss
import numpy as np
import json
import os
from dataclasses import dataclass, asdict
from typing import List, Optional


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    metadata: dict


class FAISSIndex:
    """
    Flat FAISS index for exact nearest-neighbour search.

    Stores embeddings in a flat L2 index (exact search, no approximation).
    Maintains a parallel list of Chunk objects for retrieval.

    For corpora up to ~100k chunks, flat search is fast enough (<10ms)
    and avoids the accuracy loss of IVF/HNSW approximate methods.
    """

    def __init__(self, dim=384):
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)  # inner product = cosine on normalized vecs
        self._chunks: List[Chunk] = []

    def add(self, chunks, embeddings):
        """
        Add chunks and their embeddings to the index.

        Args:
            chunks: list of Chunk
            embeddings: numpy array (N, dim) float32, L2-normalized
        """
        if len(chunks) != len(embeddings):
            raise ValueError('chunks and embeddings must have the same length')
        if embeddings.shape[1] != self.dim:
            raise ValueError('Embedding dim mismatch: expected ' + str(self.dim) +
                             ' got ' + str(embeddings.shape[1]))
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self, query_vec, k=5, min_score=0.0):
        """
        Search for k nearest chunks.

        Args:
            query_vec: numpy array (1, dim) float32
            k: number of results
            min_score: minimum similarity threshold (0-1)

        Returns:
            list of (Chunk, score) tuples, sorted by score descending
        """
        if self._index.ntotal == 0:
            return []
        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            score = float(score)
            if score < min_score:
                continue
            results.append((self._chunks[idx], score))
        return results

    @property
    def size(self):
        return self._index.ntotal

    def save(self, path):
        """Save index and chunks to disk."""
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self._index, os.path.join(path, 'index.faiss'))
        with open(os.path.join(path, 'chunks.json'), 'w') as f:
            json.dump([asdict(c) for c in self._chunks], f, indent=2)

    @classmethod
    def load(cls, path):
        """Load index and chunks from disk."""
        idx = faiss.read_index(os.path.join(path, 'index.faiss'))
        with open(os.path.join(path, 'chunks.json')) as f:
            raw = json.load(f)
        inst = cls(dim=idx.d)
        inst._index = idx
        inst._chunks = [Chunk(**c) for c in raw]
        return inst
