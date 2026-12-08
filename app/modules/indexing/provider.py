"""Embedding provider abstraction and LlamaIndex Azure OpenAI implementation."""

from abc import ABC, abstractmethod
import logging
import math
from typing import List, Optional

from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding

from app.core.exceptions import EmbeddingException

logger = logging.getLogger(__name__)


class BaseEmbeddingProvider(ABC):
    """Abstract base class defining the contract for embedding providers."""

    @abstractmethod
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for a list of input texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (list of floats).
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the canonical model name or deployment ID."""
        pass

    @abstractmethod
    def get_dimensions(self) -> int:
        """Return the expected vector dimensionality."""
        pass


class AzureOpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """Azure OpenAI embedding provider backed by LlamaIndex AzureOpenAIEmbedding."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        api_version: str,
        deployment_name: str,
        dimensions: int = 1536,
        embed_model: Optional[AzureOpenAIEmbedding] = None,
    ) -> None:
        self.endpoint = endpoint
        self.api_version = api_version
        self.deployment_name = deployment_name
        self.dimensions = dimensions

        if embed_model is not None:
            self.embed_model = embed_model
        else:
            self.embed_model = AzureOpenAIEmbedding(
                model=self.deployment_name,
                azure_deployment=self.deployment_name,
                azure_endpoint=self.endpoint,
                api_key=api_key or "dummy-key",
                api_version=self.api_version,
                dimensions=self.dimensions,
            )

        # Log: record LlamaIndex embedding provider initialization
        logger.info(
            "Initialized LlamaIndex AzureOpenAIEmbeddingProvider (deployment=%s, dimensions=%d)",
            self.deployment_name,
            self.dimensions,
        )


    def get_model_name(self) -> str:
        """Return the Azure OpenAI embedding deployment name."""
        return self.deployment_name

    def get_dimensions(self) -> int:
        """Return the expected embedding dimensionality (1536 for text-embedding-3-small)."""
        return self.dimensions

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings via LlamaIndex AzureOpenAIEmbedding for a batch of texts."""
        if not texts:
            return []

        # Sanitize whitespace-only strings to avoid API validation errors
        sanitized_texts = [t if t.strip() else " " for t in texts]
        # Log: record batch embedding request count
        logger.info(
            "Requesting %d embeddings via LlamaIndex AzureOpenAIEmbedding (deployment=%s)",
            len(sanitized_texts),
            self.deployment_name,
        )

        try:
            embeddings: List[List[float]] = await self.embed_model.aget_text_embedding_batch(
                sanitized_texts
            )
        except Exception as exc:
            # Log: record LlamaIndex embedding API failure
            logger.error("LlamaIndex Azure OpenAI embedding generation failed: %s", str(exc))
            raise EmbeddingException(
                message=f"Azure OpenAI embedding call failed: {exc}",
                error_code="AZURE_OPENAI_ERROR",
                status_code=502,
            ) from exc

        # Validate vector dimensions and numerical sanity
        for idx, emb in enumerate(embeddings):
            if len(emb) != self.dimensions:
                raise EmbeddingException(
                    message=f"Embedding dimension mismatch at index {idx}: expected {self.dimensions}, got {len(emb)}",
                    error_code="INVALID_EMBEDDING_DIMENSION",
                    status_code=500,
                )
            for val in emb:
                if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                    raise EmbeddingException(
                        message=f"Invalid non-numerical or non-finite embedding value detected at index {idx}",
                        error_code="INVALID_EMBEDDING_VALUES",
                        status_code=500,
                    )

        # Log: record validated embedding batch completion
        logger.info(
            "Generated and validated %d embeddings (%d-dim) via LlamaIndex (deployment=%s)",
            len(embeddings),
            self.dimensions,
            self.deployment_name,
        )
        return embeddings
