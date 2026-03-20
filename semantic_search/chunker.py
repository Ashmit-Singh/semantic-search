import re
from typing import List
from .indexer import Chunk


class Chunker:
    """
    Splits documents into overlapping chunks for indexing.

    Strategy: paragraph-boundary chunking with a token-count hard cap.
    Paragraph boundaries preserve semantic coherence better than
    fixed-size character splits.
    """

    def __init__(self, max_tokens=512, overlap_sentences=1):
        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences

    def chunk_text(self, text, source='unknown', start_id=0):
        if not text or not text.strip():
            return []

        paragraphs = self._split_paragraphs(text)
        chunks = []
        chunk_id = start_id

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if self._token_count(para) > self.max_tokens:
                sub_chunks = self._split_long(para)
                for sub in sub_chunks:
                    if sub.strip():
                        chunks.append(Chunk(
                            id=chunk_id, text=sub.strip(),
                            source=source, metadata={'para_split': True}
                        ))
                        chunk_id += 1
            else:
                chunks.append(Chunk(
                    id=chunk_id, text=para,
                    source=source, metadata={}
                ))
                chunk_id += 1

        return chunks

    def chunk_documents(self, docs):
        all_chunks = []
        for text, source in docs:
            chunks = self.chunk_text(text, source=source, start_id=len(all_chunks))
            all_chunks.extend(chunks)
        return all_chunks

    def _split_paragraphs(self, text):
        return re.split(r'\n\s*\n', text)

    def _split_long(self, text):
        # Try sentence-boundary split first
        sentences = re.split(r'(?<=[.!?])\s+', text)

        # Fallback: if no sentence boundaries (e.g. no punctuation),
        # split by word count so long runs always get chunked
        if len(sentences) == 1:
            words = text.split()
            words_per_chunk = max(1, int(self.max_tokens * 0.75))
            return [
                ' '.join(words[i:i + words_per_chunk])
                for i in range(0, len(words), words_per_chunk)
            ]

        chunks = []
        current = []
        current_tokens = 0
        for sent in sentences:
            t = self._token_count(sent)
            if current_tokens + t > self.max_tokens and current:
                chunks.append(' '.join(current))
                current = current[-self.overlap_sentences:] if self.overlap_sentences else []
                current_tokens = sum(self._token_count(s) for s in current)
            current.append(sent)
            current_tokens += t
        if current:
            chunks.append(' '.join(current))
        return chunks

    def _token_count(self, text):
        return int(len(text.split()) / 0.75)
