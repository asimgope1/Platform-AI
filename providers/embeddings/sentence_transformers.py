import asyncio
from threading import Lock
from typing import List, Dict, Any, Optional
from platform_core.contracts.providers import BaseEmbeddingAdapter
from platform_core.errors.exceptions import ProviderError


class SentenceTransformersEmbeddingAdapter(BaseEmbeddingAdapter):
    """Adapter for generating dense semantic embeddings using Sentence Transformers locally."""

    def __init__(self, provider_id: str, config: Dict[str, Any]):
        super().__init__(provider_id, config)
        self.model_name = (
            config.get("model")
            or config.get("model_id")
            or "intfloat/multilingual-e5-base"
        )
        self.dimension = int(config.get("dimension") or config.get("dimensions") or 768)

    _GLOBAL_MODELS: Dict[str, Any] = {}
    _GLOBAL_LOCK: Lock = Lock()

    def _get_model(self):
        if self.model_name not in self._GLOBAL_MODELS:
            with self._GLOBAL_LOCK:
                    try:
                        from sentence_transformers import SentenceTransformer
                        try:
                            self._GLOBAL_MODELS[self.model_name] = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
                        except Exception:
                            self._GLOBAL_MODELS[self.model_name] = SentenceTransformer(self.model_name, device="cpu")
                    except Exception as exc:
                        raise ProviderError(
                            self.provider_id,
                            f"Failed to load SentenceTransformer model '{self.model_name}': {exc}"
                        )
        return self._GLOBAL_MODELS[self.model_name]

    def warmup(self):
        """Pre-load model weights and warm common helpline queries into RAM cache."""
        try:
            model = self._get_model()
            common_queries = [
                "warmup",
                "Subhadra Yojana eligibility",
                "Subhadra Yojana documents",
                "Subhadra Yojana apply",
                "Subhadra Yojana benefit amount",
                "PAN card apply",
                "PAN card address change",
                "Aadhaar card lost",
                "Income certificate apply",
                "Bonafide certificate apply",
                "सुभद्रा योजना पात्रता",
                "सुभद्रा योजना दस्तावेज़",
                "सुभद्रा योजना आवेदन",
                "पैन कार्ड आवेदन",
                "इनकम सर्टिफिकेट",
            ]
            vectors = model.encode(
                common_queries,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            if not hasattr(self, "_embed_cache"):
                self._embed_cache = {}
            for q, v in zip(common_queries, vectors):
                self._embed_cache[q] = v
        except Exception:
            pass

    def _encode_sync(self, texts: List[str]) -> List[List[float]]:
        if not hasattr(self, "_embed_cache"):
            self._embed_cache = {}
        # Fast-path: cache single repeated queries to avoid CPU/GIL contention during live calls
        if len(texts) == 1:
            key = texts[0]
            cached = self._embed_cache.get(key)
            if cached is not None:
                return [cached]
        model = self._get_model()
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        result = vectors.tolist()
        if len(texts) == 1:
            if len(self._embed_cache) > 512:
                self._embed_cache.clear()
            self._embed_cache[texts[0]] = result[0]
        return result

    async def generate_embeddings(self, texts: List[str], model: str = "") -> List[List[float]]:
        if not texts:
            return []

        # Run model inference in thread pool to avoid blocking the async event loop
        return await asyncio.to_thread(self._encode_sync, texts)
