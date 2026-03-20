"""semantic-search — FAISS + Sentence Transformers semantic search pipeline."""

__version__ = '0.1.0'
__author__ = 'Ashmit Singh'

from .pipeline import SemanticSearchPipeline, SearchResponse, SearchResult
from .embedder import Embedder
from .indexer import FAISSIndex, Chunk
from .chunker import Chunker

__all__ = [
    'SemanticSearchPipeline', 'SearchResponse', 'SearchResult',
    'Embedder', 'FAISSIndex', 'Chunk', 'Chunker',
]
