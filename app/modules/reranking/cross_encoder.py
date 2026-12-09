"""Cross-encoder chunk rerankers (FlashRank ONNX and BGE-reranker-v2-m3)."""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from app.core.logging_utils import format_log_msg
from app.modules.reranking.base import BaseReranker
from app.modules.reranking.helpers import (
    build_ranked_chunk,
    clamp_score,
    finalize_ranked_chunks,
    format_chunk_for_reranking,
    log_rerank_summary,
    sigmoid,
)
from app.modules.reranking.schemas import RankedChunk
from app.modules.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class FlashRankReranker(BaseReranker):
    """Lightweight ONNX cross-encoder reranker powered by FlashRank.

    Defaults to `ms-marco-MultiBERT-L-12` for fast CPU inference without PyTorch.
    """

    def __init__(
        self,
        model_name: str = "ms-marco-MultiBERT-L-12",
        max_length: int = 512,
        cache_dir: Optional[str] = "./data/models/flashrank",
        ranker: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.cache_dir = cache_dir
        self._ranker = ranker

    def _get_ranker(self) -> Any:
        """Lazily initialize the FlashRank Ranker instance."""
        if self._ranker is None:
            try:
                from flashrank import Ranker
            except ImportError as exc:
                raise ImportError(
                    "flashrank is required for FlashRankReranker. "
                    "Install it with: pip install flashrank"
                ) from exc

            kwargs: Dict[str, Any] = {
                "model_name": self.model_name,
                "max_length": self.max_length,
            }
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir

            load_start = time.perf_counter()
            logger.info(
                format_log_msg(
                    module="reranking",
                    status="loading_model",
                    strategy="flashrank",
                    model=self.model_name,
                    max_length=self.max_length,
                    cache_dir=self.cache_dir,
                )
            )
            self._ranker = Ranker(**kwargs)
            load_ms = (time.perf_counter() - load_start) * 1000.0
            logger.info(
                format_log_msg(
                    module="reranking",
                    status="model_loaded",
                    duration_ms=load_ms,
                    strategy="flashrank",
                    model=self.model_name,
                )
            )
        return self._ranker

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        keywords: Optional[List[str]] = None,
    ) -> List[RankedChunk]:
        """Rerank candidate chunks using FlashRank cross-encoder scores."""
        if not chunks:
            return []

        start = time.perf_counter()
        ranker = self._get_ranker()
        passages = [
            {"id": idx, "text": format_chunk_for_reranking(chunk)}
            for idx, chunk in enumerate(chunks)
        ]

        try:
            from flashrank import RerankRequest
            rerank_request: Any = RerankRequest(query=query, passages=passages)
        except ImportError as exc:
            if self._ranker is None:
                raise ImportError(
                    "flashrank is required for FlashRankReranker. "
                    "Install it with: pip install flashrank"
                ) from exc
            rerank_request = {"query": query, "passages": passages}

        results = ranker.rerank(rerank_request)
        scores_by_idx: Dict[int, float] = {
            int(item["id"]): float(item["score"])
            for item in results
        }

        scored_candidates: List[RankedChunk] = []
        for idx, chunk in enumerate(chunks):
            raw_score = scores_by_idx.get(idx, 0.0)
            score = clamp_score(raw_score)
            explanation = (
                f"cross_encoder(flashrank:{self.model_name}) "
                f"rerank={score:.4f} [onnx cross-encoder score]"
            )
            scored_candidates.append(
                build_ranked_chunk(
                    chunk=chunk,
                    original_rank=idx + 1,
                    rerank_score=score,
                    score_explanation=explanation,
                )
            )

        ranked = finalize_ranked_chunks(scored_candidates)
        log_rerank_summary(
            logger,
            strategy="flashrank",
            model=self.model_name,
            ranked=ranked,
            duration_ms=(time.perf_counter() - start) * 1000.0,
        )
        return ranked


class BGEReranker(BaseReranker):
    """High-accuracy cross-encoder reranker using BAAI/bge-reranker-v2-m3 via SentenceTransformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 1024,
        batch_size: int = 16,
        device: Optional[str] = None,
        model: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device
        self._model = model

    def _get_model(self) -> Any:
        """Lazily initialize the SentenceTransformers CrossEncoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers (with torch) is required for BGEReranker. "
                    "Install it with: pip install sentence-transformers"
                ) from exc

            kwargs: Dict[str, Any] = {
                "model_name_or_path": self.model_name,
                "max_length": self.max_length,
            }
            if self.device:
                kwargs["device"] = self.device

            load_start = time.perf_counter()
            logger.info(
                format_log_msg(
                    module="reranking",
                    status="loading_model",
                    strategy="bge",
                    model=self.model_name,
                    max_length=self.max_length,
                    device=self.device or "auto",
                )
            )
            self._model = CrossEncoder(**kwargs)
            load_ms = (time.perf_counter() - load_start) * 1000.0
            logger.info(
                format_log_msg(
                    module="reranking",
                    status="model_loaded",
                    duration_ms=load_ms,
                    strategy="bge",
                    model=self.model_name,
                )
            )
        return self._model

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        keywords: Optional[List[str]] = None,
    ) -> List[RankedChunk]:
        """Rerank candidate chunks using BGE cross-encoder logits normalized via sigmoid."""
        if not chunks:
            return []

        start = time.perf_counter()
        model = self._get_model()
        pairs: List[Tuple[str, str]] = [
            (query, format_chunk_for_reranking(chunk))
            for chunk in chunks
        ]
        raw_logits = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        scored_candidates: List[RankedChunk] = []
        for idx, (chunk, raw_logit) in enumerate(zip(chunks, raw_logits)):
            logit_val = float(raw_logit)
            prob_score = clamp_score(sigmoid(logit_val))
            explanation = (
                f"cross_encoder(bge:{self.model_name}) "
                f"rerank={prob_score:.4f} (raw_logit={logit_val:.4f}) "
                f"[sigmoid-normalized cross-encoder score]"
            )
            scored_candidates.append(
                build_ranked_chunk(
                    chunk=chunk,
                    original_rank=idx + 1,
                    rerank_score=prob_score,
                    score_explanation=explanation,
                )
            )

        ranked = finalize_ranked_chunks(scored_candidates)
        log_rerank_summary(
            logger,
            strategy="bge",
            model=self.model_name,
            ranked=ranked,
            duration_ms=(time.perf_counter() - start) * 1000.0,
        )
        return ranked
