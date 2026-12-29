import asyncio
from collections import OrderedDict
from threading import Lock
from typing import List, Dict, Any, Optional
from platform_core.contracts.providers import BaseEmbeddingAdapter
from platform_core.errors.exceptions import ProviderError

_CACHE_MAX_SIZE = 1024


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
    _GLOBAL_EMBED_CACHE: "OrderedDict[tuple[str, str], List[float]]" = OrderedDict()
    _GLOBAL_CACHE_LOCK: Lock = Lock()

    @staticmethod
    def _normalize_key(text: str) -> str:
        return " ".join((text or "").strip().lower().split())

    def _get_model(self):
        if self.model_name not in self._GLOBAL_MODELS:
            with self._GLOBAL_LOCK:
                if self.model_name not in self._GLOBAL_MODELS:
                    try:
                        from sentence_transformers import SentenceTransformer
                        try:
                            self._GLOBAL_MODELS[self.model_name] = SentenceTransformer(
                                self.model_name, device="cpu", local_files_only=True
                            )
                        except Exception:
                            self._GLOBAL_MODELS[self.model_name] = SentenceTransformer(
                                self.model_name, device="cpu"
                            )
                    except Exception as exc:
                        raise ProviderError(
                            self.provider_id,
                            f"Failed to load SentenceTransformer model '{self.model_name}': {exc}"
                        )
        return self._GLOBAL_MODELS[self.model_name]

    def warmup(self):
        """Pre-load model weights and warm common EN/HI/OR helpline queries into shared LRU cache."""
        try:
            model = self._get_model()
            common_queries = [
                "warmup",
                "Subhadra Yojana eligibility",
                "Subhadra Yojana documents",
                "Subhadra Yojana apply",
                "Subhadra Yojana benefit amount",
                "Subhadra Yojana age limit",
                "PAN card apply",
                "PAN card lost duplicate reprint",
                "PAN card address change",
                "Aadhaar card lost",
                "Aadhaar card update",
                "Income certificate apply",
                "Income certificate documents",
                "Caste certificate apply",
                "Caste certificate documents",
                "Residence certificate apply",
                "Residence certificate field verification",
                "Bonafide certificate apply",
                "Bonafide certificate documents",
                "सुभद्रा योजना पात्रता",
                "सुभद्रा योजना दस्तावेज़",
                "सुभद्रा योजना आवेदन",
                "पैन कार्ड आवेदन",
                "इनकम सर्टिफिकेट",
                "जाति प्रमाण पत्र",
                "निवास प्रमाण पत्र",
                "बोनाफाइड सर्टिफिकेट",
                "ସୁଭଦ୍ରା ଯୋଜନା",
                "ଆଧାର କାର୍ଡ",
                "ଜାତି ପ୍ରମାଣପତ୍ର",
            ]
            vectors = model.encode(
                common_queries,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            with self._GLOBAL_CACHE_LOCK:
                for q, v in zip(common_queries, vectors):
                    ck = (self.model_name, self._normalize_key(q))
                    self._GLOBAL_EMBED_CACHE[ck] = v
                    self._GLOBAL_EMBED_CACHE.move_to_end(ck)
        except Exception:
            pass

    def _encode_sync(self, texts: List[str]) -> List[List[float]]:
        # Fast-path: check shared LRU cache for single queries before touching CPU/GIL
        if len(texts) == 1:
            ck = (self.model_name, self._normalize_key(texts[0]))
            with self._GLOBAL_CACHE_LOCK:
                cached = self._GLOBAL_EMBED_CACHE.get(ck)
                if cached is not None:
                    self._GLOBAL_EMBED_CACHE.move_to_end(ck)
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
            ck = (self.model_name, self._normalize_key(texts[0]))
            with self._GLOBAL_CACHE_LOCK:
                self._GLOBAL_EMBED_CACHE[ck] = result[0]
                self._GLOBAL_EMBED_CACHE.move_to_end(ck)
                while len(self._GLOBAL_EMBED_CACHE) > _CACHE_MAX_SIZE:
                    self._GLOBAL_EMBED_CACHE.popitem(last=False)
        return result

    async def generate_embeddings(self, texts: List[str], model: str = "") -> List[List[float]]:
        if not texts:
            return []

        # Run model inference in thread pool to avoid blocking the async event loop
        return await asyncio.to_thread(self._encode_sync, texts)
