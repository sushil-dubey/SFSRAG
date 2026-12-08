"""Reciprocal Rank Fusion (RRF) via LlamaIndex QueryFusionRetriever."""

import logging
from typing import Dict, List, Tuple

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, QueryBundle

from app.core.logging_utils import TimedBlock

logger = logging.getLogger(__name__)


class HRPolicyFusionRetriever(QueryFusionRetriever):
    """LlamaIndex QueryFusionRetriever configured for deterministic Reciprocal Rank Fusion (RRF).

    Uses `FUSION_MODES.RECIPROCAL_RANK` with `num_queries=1` (no LLM query expansion),
    deduplicates across retrievers by authoritative `chunk_id`, supports configurable `rrf_k`,
    and merges modality telemetry (dense_score, dense_rank, bm25_score, bm25_rank, rrf_score)
    onto fused NodeWithScore metadata.
    """

    def __init__(
        self,
        retrievers: List[BaseRetriever],
        similarity_top_k: int = 10,
        rrf_k: int = 60,
        use_async: bool = True,
    ) -> None:
        super().__init__(
            retrievers=retrievers,
            llm=MockLLM(),
            mode=FUSION_MODES.RECIPROCAL_RANK,
            similarity_top_k=max(1, similarity_top_k),
            num_queries=1,
            use_async=use_async,
        )
        self._rrf_k = max(1, int(rrf_k))

    async def _run_async_queries(
        self,
        queries: List[QueryBundle],
    ) -> Dict[Tuple[str, int], List[NodeWithScore]]:
        with TimedBlock(logger, "mongo_validation") as timer:
            results = await super()._run_async_queries(queries)
            total_valid = sum(len(nodes) for nodes in results.values())
            timer.set_extra(streams=len(results), valid_chunks=total_valid)
            return results

    def _reciprocal_rerank_fusion(
        self,
        results: Dict[Tuple[str, int], List[NodeWithScore]],
    ) -> List[NodeWithScore]:
        """Merge multi-retriever NodeWithScore lists using chunk_id-keyed Reciprocal Rank Fusion."""
        with TimedBlock(logger, "rrf_fusion") as rrf_timer:
            fused_scores: Dict[str, float] = {}
            nodes_by_chunk_id: Dict[str, NodeWithScore] = {}

            for nodes_with_scores in results.values():
                sorted_nodes = sorted(
                    nodes_with_scores,
                    key=lambda item: float(item.score or 0.0),
                    reverse=True,
                )
                for rank_idx, item in enumerate(sorted_nodes, start=1):
                    meta = dict(item.node.metadata or {})
                    chunk_id = str(meta.get("chunk_id") or item.node.node_id)
                    fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (1.0 / (self._rrf_k + rank_idx))

                    if chunk_id not in nodes_by_chunk_id:
                        nodes_by_chunk_id[chunk_id] = NodeWithScore(
                            node=item.node.model_copy(update={"metadata": meta}),
                            score=item.score,
                        )
                    else:
                        existing_meta = dict(nodes_by_chunk_id[chunk_id].node.metadata or {})
                        # Merge modality fields without overwriting dense metadata with BM25 zeroes
                        for field in ("dense_score", "dense_rank", "bm25_score", "bm25_rank"):
                            if existing_meta.get(field) is None and meta.get(field) is not None:
                                existing_meta[field] = meta[field]
                        if float(meta.get("similarity_score") or 0.0) > float(existing_meta.get("similarity_score") or 0.0):
                            existing_meta["similarity_score"] = meta["similarity_score"]
                        nodes_by_chunk_id[chunk_id].node.metadata = existing_meta

            fused_nodes: List[NodeWithScore] = []
            for chunk_id, raw_score in fused_scores.items():
                node_with_score = nodes_by_chunk_id[chunk_id]
                meta = dict(node_with_score.node.metadata or {})
                rrf_val = round(raw_score, 6)
                meta["rrf_score"] = rrf_val
                meta["retrieval_mode"] = "hybrid"
                node_with_score.node.metadata = meta
                node_with_score.score = rrf_val
                fused_nodes.append(node_with_score)

            fused_nodes.sort(
                key=lambda item: (
                    -float(item.score or 0.0),
                    -float((item.node.metadata or {}).get("similarity_score") or 0.0),
                    -float((item.node.metadata or {}).get("bm25_score") or 0.0),
                )
            )

            def _has_dense(meta: dict) -> bool:
                return meta.get("dense_rank") is not None or meta.get("dense_score") is not None

            def _has_bm25(meta: dict) -> bool:
                return meta.get("bm25_rank") is not None or meta.get("bm25_score") is not None

            overlap_count = sum(
                1 for item in fused_nodes
                if _has_dense(item.node.metadata or {}) and _has_bm25(item.node.metadata or {})
            )
            dense_only_count = sum(
                1 for item in fused_nodes
                if _has_dense(item.node.metadata or {}) and not _has_bm25(item.node.metadata or {})
            )
            bm25_only_count = sum(
                1 for item in fused_nodes
                if _has_bm25(item.node.metadata or {}) and not _has_dense(item.node.metadata or {})
            )
            top_rrf = f"{float(fused_nodes[0].score or 0.0):.6f}" if fused_nodes else None

            rrf_timer.set_extra(
                streams=len(results),
                fused_count=len(fused_nodes),
                overlap=overlap_count,
                dense_only=dense_only_count,
                bm25_only=bm25_only_count,
                top_rrf=top_rrf,
            )
            logger.info(
                "LlamaIndex QueryFusionRetriever (RRF) merged %d retriever stream(s) -> %d unique chunks (overlap=%d, dense_only=%d, bm25_only=%d, k=%d)",
                len(results),
                len(fused_nodes),
                overlap_count,
                dense_only_count,
                bm25_only_count,
                self._rrf_k,
            )
            return fused_nodes
