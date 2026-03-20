from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:
    """
    Wraps sentence-transformers to produce normalized embeddings.
    Uses all-MiniLM-L6-v2 by default — fast, accurate, 384-dim.
    """

    def __init__(self, model_name='all-MiniLM-L6-v2', device=None):
        self.model_name = model_name
        self._model = None
        self._device = device

    def _load(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    def embed(self, texts, normalize=True, batch_size=64, show_progress=False):
        """
        Embed a list of strings.

        Args:
            texts: list of str
            normalize: L2-normalize for cosine similarity via dot product
            batch_size: inference batch size
            show_progress: show tqdm bar

        Returns:
            numpy array (N, dim) float32
        """
        if not texts:
            raise ValueError('texts list is empty')
        model = self._load()
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)

    def embed_one(self, text, normalize=True):
        """Embed a single string. Returns (1, dim) array."""
        return self.embed([text], normalize=normalize)

    @property
    def dim(self):
        return self._load().get_sentence_embedding_dimension()
