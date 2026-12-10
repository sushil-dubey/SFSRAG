"""Factory for instantiating configured chunk rerankers."""

import logging
from app.config import Settings
from app.modules.reranking.base import BaseReranker
from app.modules.reranking.cross_encoder import BGEReranker, FlashRankReranker
from app.modules.reranking.reranker import DeterministicV1Reranker

logger = logging.getLogger(__name__)


def create_reranker(settings: Settings) -> BaseReranker:
    """Create a BaseReranker instance based on `settings.RERANKER_MODE`."""
    mode = (settings.RERANKER_MODE or "deterministic").strip().lower()

    if mode == "deterministic":
        logger.info("Using DeterministicV1Reranker")
        return DeterministicV1Reranker()

    if mode == "flashrank":
        logger.info(
            "Using FlashRankReranker (model=%s, max_length=%d)",
            settings.FLASHRANK_MODEL,
            settings.FLASHRANK_MAX_LENGTH,
        )
        return FlashRankReranker(
            model_name=settings.FLASHRANK_MODEL,
            max_length=settings.FLASHRANK_MAX_LENGTH,
            cache_dir=settings.FLASHRANK_CACHE_DIR,
        )

    if mode == "bge":
        logger.info(
            "Using BGEReranker (model=%s, max_length=%d, device=%s)",
            settings.BGE_RERANKER_MODEL,
            settings.BGE_MAX_LENGTH,
            settings.BGE_DEVICE or "auto",
        )
        return BGEReranker(
            model_name=settings.BGE_RERANKER_MODEL,
            max_length=settings.BGE_MAX_LENGTH,
            batch_size=settings.BGE_BATCH_SIZE,
            device=settings.BGE_DEVICE,
        )

    if mode == "bge_large":
        logger.info(
            "Using BGEReranker (model=%s, max_length=%d, device=%s)",
            settings.BGE_LARGE_MODEL,
            settings.BGE_LARGE_MAX_LENGTH,
            settings.BGE_DEVICE or "auto",
        )
        return BGEReranker(
            model_name=settings.BGE_LARGE_MODEL,
            max_length=settings.BGE_LARGE_MAX_LENGTH,
            batch_size=settings.BGE_BATCH_SIZE,
            device=settings.BGE_DEVICE,
        )

    raise ValueError(
        f"Unsupported RERANKER_MODE '{settings.RERANKER_MODE}'. "
        "Expected one of: 'deterministic', 'flashrank', 'bge', 'bge_large'."
    )
