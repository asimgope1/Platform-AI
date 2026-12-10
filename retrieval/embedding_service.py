from typing import List, Optional
from providers.registry import provider_registry


class EmbeddingService:
    """Service generating vector embeddings using the configured embedding adapter."""

    def __init__(self, provider_id: Optional[str] = None, model: Optional[str] = None):
        if provider_id is None:
            if model in ("google/embeddinggemma-2", "embeddinggemma-2"):
                provider_id = "colab-embeddinggemma-2"
            elif model == "text-embedding-3-small":
                provider_id = "default"
            # Prefer local E5-768 (matches DocumentChunk.embedding_768) before Google/MiniLM.
            elif "semantic-default" in provider_registry.embedding_adapters:
                provider_id = "semantic-default"
                model = model or "intfloat/multilingual-e5-base"
            elif "sentence_transformers" in provider_registry.embedding_adapters:
                provider_id = "sentence_transformers"
                model = model or "intfloat/multilingual-e5-base"
            elif "google-embeddings" in provider_registry.embedding_adapters:
                provider_id = "google-embeddings"
                model = model or "text-embedding-004"
            elif "google_genai" in provider_registry.embedding_adapters:
                provider_id = "google_genai"
                model = model or "text-embedding-004"
            else:
                provider_id = "default"
                model = model or "text-embedding-004"

        self.provider_id = provider_id
        # Keep the E5 model name when the semantic-default provider is selected explicitly.
        if model:
            self.model = model
        elif provider_id in ("semantic-default", "sentence_transformers"):
            self.model = "intfloat/multilingual-e5-base"
        else:
            self.model = "text-embedding-3-small"

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        adapter = provider_registry.get_embedding_adapter(self.provider_id)
        return await adapter.generate_embeddings(texts, self.model)

    async def embed_query(self, query: str) -> List[float]:
        res = await self.embed_texts([query])
        return res[0] if res else []
