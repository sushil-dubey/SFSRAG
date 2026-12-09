"""Shared helper utilities for chunk rerankers."""

import logging
import math
from typing import List

from app.core.logging_utils import format_log_msg
from app.modules.reranking.schemas import RankedChunk
from app.modules.retrieval.schemas import RetrievedChunk


def format_chunk_for_reranking(chunk: RetrievedChunk) -> str:
    """Format chunk text with optional heading breadcrumb context for cross-encoder scoring."""
    if chunk.heading_path:
        header = " > ".join(part.strip() for part in chunk.heading_path if part and part.strip())
    elif chunk.heading and chunk.heading.strip():
        header = chunk.heading.strip()
    else:
        header = ""

    if header:
        return f"[{header}]\n{chunk.content}"
    return chunk.content


def sigmoid(score: float) -> float:
    """Numerically stable sigmoid mapping raw logits to (0.0, 1.0)."""
    if score >= 0:
        exp_neg = math.exp(-score)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(score)
    return exp_pos / (1.0 + exp_pos)


def clamp_score(score: float) -> float:
    """Clamp and round a relevance score to [0.0, 1.0]."""
    return round(min(1.0, max(0.0, float(score))), 4)


def build_ranked_chunk(
    chunk: RetrievedChunk,
    original_rank: int,
    rerank_score: float,
    score_explanation: str,
    lexical_score: float = 0.0,
    heading_score: float = 0.0,
) -> RankedChunk:
    """Construct a RankedChunk preserving all retrieval metadata and scores."""
    return RankedChunk(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_name=chunk.document_name,
        document_type=chunk.document_type,
        version=chunk.version,
        content=chunk.content,
        heading=chunk.heading,
        heading_path=chunk.heading_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        similarity_score=chunk.similarity_score,
        school_id=chunk.school_id,
        group_id=chunk.group_id,
        branch_id=chunk.branch_id,
        effective_from=chunk.effective_from,
        effective_to=chunk.effective_to,
        retrieval_mode=chunk.retrieval_mode,
        dense_score=chunk.dense_score,
        dense_rank=chunk.dense_rank,
        bm25_score=chunk.bm25_score,
        bm25_rank=chunk.bm25_rank,
        rrf_score=chunk.rrf_score,
        rerank_score=clamp_score(rerank_score),
        lexical_score=clamp_score(lexical_score),
        heading_score=clamp_score(heading_score),
        original_rank=original_rank,
        rerank_rank=original_rank,
        score_explanation=score_explanation,
    )


def finalize_ranked_chunks(candidates: List[RankedChunk]) -> List[RankedChunk]:
    """Sort candidates by rerank_score descending and assign 1-based rerank_rank."""
    candidates.sort(
        key=lambda c: (-c.rerank_score, -c.similarity_score, c.original_rank)
    )
    for final_rank, candidate in enumerate(candidates, start=1):
        candidate.rerank_rank = final_rank
    return candidates


def log_rerank_summary(
    log: logging.Logger,
    strategy: str,
    model: str,
    ranked: List[RankedChunk],
    duration_ms: float,
) -> None:
    """Emit structured summary and debug rank-shift logs for a reranking pass."""
    if not ranked:
        log.info(
            format_log_msg(
                module="reranking",
                status="empty",
                duration_ms=duration_ms,
                strategy=strategy,
                model=model,
                candidates=0,
            )
        )
        return

    top = ranked[0]
    promoted = sum(1 for c in ranked if c.rerank_rank < c.original_rank)
    log.info(
        format_log_msg(
            module="reranking",
            status="completed",
            duration_ms=duration_ms,
            strategy=strategy,
            model=model,
            candidates=len(ranked),
            top_score=f"{top.rerank_score:.4f}",
            top_chunk_id=top.chunk_id,
            top_orig_rank=top.original_rank,
            promoted=promoted,
        )
    )
    if log.isEnabledFor(logging.DEBUG):
        preview = ", ".join(
            f"{c.chunk_id}({c.original_rank}->{c.rerank_rank}:{c.rerank_score:.4f})"
            for c in ranked[:5]
        )
        log.debug(
            format_log_msg(
                module="reranking",
                status="top_candidates",
                strategy=strategy,
                preview=preview,
            )
        )
