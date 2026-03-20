import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from semantic_search.chunker import Chunker
from semantic_search.indexer import FAISSIndex, Chunk
from semantic_search.pipeline import SemanticSearchPipeline


# ── Chunker ──────────────────────────────────────────────────────────────────

class TestChunker:
    def test_basic_chunk(self):
        c = Chunker()
        chunks = c.chunk_text('Hello world. This is a test.', source='doc1')
        assert len(chunks) >= 1
        assert all(isinstance(ch, Chunk) for ch in chunks)

    def test_empty_text_returns_empty(self):
        assert Chunker().chunk_text('') == []
        assert Chunker().chunk_text('   ') == []

    def test_source_preserved(self):
        chunks = Chunker().chunk_text('Some text here.', source='myfile.txt')
        assert all(ch.source == 'myfile.txt' for ch in chunks)

    def test_ids_are_sequential(self):
        chunks = Chunker().chunk_text('Para one.\n\nPara two.\n\nPara three.', source='x')
        ids = [ch.id for ch in chunks]
        assert ids == list(range(len(ids)))

    def test_start_id_offset(self):
        chunks = Chunker().chunk_text('Some text.', source='x', start_id=10)
        assert chunks[0].id == 10

    def test_long_paragraph_split(self):
        long_para = ' '.join(['word'] * 600)
        chunks = Chunker(max_tokens=100).chunk_text(long_para, source='x')
        assert len(chunks) > 1

    def test_chunk_documents(self):
        docs = [('Text A.', 'a.txt'), ('Text B.', 'b.txt')]
        chunks = Chunker().chunk_documents(docs)
        sources = {ch.source for ch in chunks}
        assert 'a.txt' in sources and 'b.txt' in sources


# ── FAISSIndex ────────────────────────────────────────────────────────────────

class TestFAISSIndex:
    def _make_chunks(self, n):
        return [Chunk(id=i, text='text ' + str(i), source='src', metadata={}) for i in range(n)]

    def _make_vecs(self, n, dim=16):
        vecs = np.random.randn(n, dim).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / norms

    def test_add_and_size(self):
        idx = FAISSIndex(dim=16)
        idx.add(self._make_chunks(5), self._make_vecs(5))
        assert idx.size == 5

    def test_search_returns_results(self):
        idx = FAISSIndex(dim=16)
        chunks = self._make_chunks(10)
        vecs = self._make_vecs(10)
        idx.add(chunks, vecs)
        q = self._make_vecs(1)
        results = idx.search(q, k=3)
        assert len(results) == 3
        assert all(isinstance(r[0], Chunk) for r in results)
        assert all(isinstance(r[1], float) for r in results)

    def test_search_empty_index(self):
        idx = FAISSIndex(dim=16)
        assert idx.search(self._make_vecs(1), k=5) == []

    def test_search_min_score_filters(self):
        idx = FAISSIndex(dim=16)
        idx.add(self._make_chunks(5), self._make_vecs(5))
        results = idx.search(self._make_vecs(1), k=5, min_score=2.0)  # impossible score
        assert results == []

    def test_mismatched_lengths_raises(self):
        idx = FAISSIndex(dim=16)
        with pytest.raises(ValueError):
            idx.add(self._make_chunks(3), self._make_vecs(5))

    def test_wrong_dim_raises(self):
        idx = FAISSIndex(dim=16)
        with pytest.raises(ValueError):
            idx.add(self._make_chunks(3), self._make_vecs(3, dim=32))

    def test_save_load(self, tmp_path):
        idx = FAISSIndex(dim=16)
        idx.add(self._make_chunks(4), self._make_vecs(4))
        idx.save(str(tmp_path))
        loaded = FAISSIndex.load(str(tmp_path))
        assert loaded.size == 4


# ── Pipeline ─────────────────────────────────────────────────────────────────

def make_fake_embedder(dim=16):
    """Returns a mock Embedder that produces random normalized vectors."""
    mock = MagicMock()
    def embed(texts, **kwargs):
        n = len(texts)
        vecs = np.random.randn(n, dim).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / norms
    def embed_one(text, **kwargs):
        v = np.random.randn(1, dim).astype(np.float32)
        return v / np.linalg.norm(v)
    mock.embed.side_effect = embed
    mock.embed_one.side_effect = embed_one
    mock.dim = dim
    return mock


class TestPipeline:
    def _pipe_with_mock(self, dim=16):
        pipe = SemanticSearchPipeline(min_score=0.0)
        pipe.embedder = make_fake_embedder(dim)
        return pipe

    def test_build_and_search(self):
        pipe = self._pipe_with_mock()
        docs = [('Machine learning is a field of AI.', 'doc1'),
                ('Python is a programming language.', 'doc2'),
                ('FAISS is a library for similarity search.', 'doc3')]
        pipe.build(docs)
        assert pipe.index_size > 0
        response = pipe.search('AI and machine learning')
        assert response.total_results > 0
        assert response.latency_ms >= 0

    def test_search_response_structure(self):
        pipe = self._pipe_with_mock()
        pipe.build([('Some text about NLP.', 'src')])
        r = pipe.search('natural language')
        assert hasattr(r, 'query')
        assert hasattr(r, 'results')
        assert hasattr(r, 'latency_ms')
        assert hasattr(r, 'withheld')
        assert hasattr(r, 'index_size')

    def test_to_dict_serializable(self):
        import json
        pipe = self._pipe_with_mock()
        pipe.build([('Test document.', 'src')])
        d = pipe.search('test').to_dict()
        json.dumps(d)  # must not raise

    def test_results_ranked_by_score(self):
        pipe = self._pipe_with_mock()
        pipe.build([('A', 's1'), ('B', 's2'), ('C', 's3')])
        r = pipe.search('query')
        scores = [x.score for x in r.results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_query_raises(self):
        pipe = self._pipe_with_mock()
        pipe.build([('Some text.', 'src')])
        with pytest.raises(ValueError):
            pipe.search('')

    def test_search_before_build_raises(self):
        with pytest.raises(RuntimeError):
            SemanticSearchPipeline().search('query')

    def test_empty_documents_raises(self):
        pipe = self._pipe_with_mock()
        with pytest.raises(ValueError):
            pipe.build([])

    def test_withheld_flag_when_no_results(self):
        pipe = self._pipe_with_mock()
        pipe.build([('Some text.', 'src')])
        pipe.min_score = 2.0  # impossible threshold
        r = pipe.search('query')
        assert r.withheld is True

    def test_save_load(self, tmp_path):
        pipe = self._pipe_with_mock()
        pipe.build([('A doc about AI.', 'src1'), ('Another doc.', 'src2')])
        pipe.save(str(tmp_path))
        loaded = SemanticSearchPipeline.load(str(tmp_path), min_score=0.0)
        loaded.embedder = make_fake_embedder()
        r = loaded.search('AI')
        assert r.index_size > 0
