"""Retrieval Service orchestrating query understanding, LlamaIndex dense/BM25 retrievers, and QueryFusionRetriever RRF."""

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from llama_index.core.schema import QueryBundle

from app.api.dependencies import SchoolContext
from app.core.exceptions import AppException, EmbeddingException
from app.core.logging_utils import TimedBlock, format_log_msg, sanitize_log_text
from app.modules.bm25.base import BaseBM25IndexProvider
from app.modules.indexing.provider import BaseEmbeddingProvider
from app.modules.indexing.repository import IndexingRepository, VectorIndexRepository
from app.modules.ingestion.repository import DocumentRepository
from app.modules.retrieval.filtering import PolicyScopeFilter
from app.modules.retrieval.fusion import HRPolicyFusionRetriever
from app.modules.retrieval.retrievers import (
    BM25PolicyRetriever,
    DensePolicyRetriever,
    build_bm25_tenant_filters,
    node_with_score_to_retrieved_chunk,
    raw_vectors_to_nodes,
)
from app.modules.retrieval.schemas import (
    QueryUnderstandingResult,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)
from app.modules.retrieval.understanding import QueryUnderstandingService
from app.schemas.common import current_utc_time

logger = logging.getLogger(__name__)


class RetrievalService:
    """Coordinates query understanding, LlamaIndex dense & BM25 retrieval, RRF fusion, and MongoDB validation."""

    def __init__(
        self,
        document_repo: DocumentRepository,
        indexing_repo: IndexingRepository,
        vector_repo: VectorIndexRepository,
        embedding_provider: BaseEmbeddingProvider,
        bm25_provider: Optional[BaseBM25IndexProvider] = None,
        retrieval_mode: str = "dense",
        hybrid_dense_top_k: int = 20,
        hybrid_bm25_top_k: int = 20,
        hybrid_rrf_k: int = 60,
        understanding_service: Optional[QueryUnderstandingService] = None,
        policy_filter: Optional[PolicyScopeFilter] = None,
        candidate_pool_size: int = 20,
        similarity_threshold: float = 0.0,
    ) -> None:
        self.document_repo = document_repo
        self.indexing_repo = indexing_repo
        self.vector_repo = vector_repo
        self.embedding_provider = embedding_provider
        self.bm25_provider = bm25_provider
        self.retrieval_mode = (retrieval_mode or "dense").strip().lower()
        self.hybrid_dense_top_k = max(1, hybrid_dense_top_k)
        self.hybrid_bm25_top_k = max(1, hybrid_bm25_top_k)
        self.hybrid_rrf_k = max(1, hybrid_rrf_k)
        self.understanding_service = understanding_service or QueryUnderstandingService()
        self.policy_filter = policy_filter or PolicyScopeFilter()
        self.candidate_pool_size = max(5, candidate_pool_size)
        self.similarity_threshold = max(0.0, min(1.0, float(similarity_threshold)))

    async def _embed_query(self, query: str) -> List[float]:
        """Generate vector embedding for the normalized query string."""
        async with TimedBlock(logger, "query_embedding"):
            try:
                vectors = await self.embedding_provider.embed_texts([query])
                if not vectors or not vectors[0]:
                    raise EmbeddingException(
                        message="Embedding provider returned empty vector representation for query",
                        error_code="QUERY_EMBEDDING_EMPTY",
                        status_code=502,
                    )
                return vectors[0]
            except Exception as exc:
                logger.error("Failed to generate query embedding: %s", exc)
                if isinstance(exc, AppException):
                    raise
                raise EmbeddingException(
                    message=f"Failed to generate query embedding: {exc}",
                    error_code="AZURE_OPENAI_ERROR",
                    status_code=502,
                ) from exc

    async def retrieve(
        self,
        request: RetrievalRequest,
        school_context: SchoolContext,
    ) -> RetrievalResponse:
        """Execute retrieval pipeline with strict scoping and authoritative MongoDB validation.

        Supports both 'dense' and 'hybrid' (LlamaIndex QueryFusionRetriever RRF) modes.
        """
        requested_top_k = min(max(1, request.top_k), 50)
        start_meta: Dict[str, Any] = {
            "mode": self.retrieval_mode,
            "top_k": requested_top_k,
            "school_id": school_context.school_id or "unspecified",
            "group_id": school_context.group_id,
            "branch_id": school_context.branch_id,
            "state": school_context.state,
            "sim_threshold": self.similarity_threshold if self.similarity_threshold > 0 else None,
        }

        async with TimedBlock(logger, "total_retrieval", start_kwargs=start_meta) as total_timer:
            with TimedBlock(logger, "query_understanding") as timer:
                understanding = self.understanding_service.understand_query(
                    query=request.question,
                    school_context=school_context,
                    employee_context=request.employee_context,
                    as_of_date=request.as_of_date,
                )
                emp_parts = []
                if understanding.employee_context:
                    if understanding.employee_context.staff_category:
                        emp_parts.append(f"staff={understanding.employee_context.staff_category}")
                    if understanding.employee_context.employment_type:
                        emp_parts.append(f"type={understanding.employee_context.employment_type}")
                    if understanding.employee_context.department:
                        emp_parts.append(f"dept={understanding.employee_context.department}")
                timer.set_extra(
                    intent=understanding.intent,
                    keywords=len(understanding.extracted_keywords),
                    employee_ctx=",".join(emp_parts) if emp_parts else "none",
                )

            if self.retrieval_mode == "hybrid":
                response = await self._retrieve_hybrid(understanding, school_context, requested_top_k)
            else:
                response = await self._retrieve_dense(understanding, school_context, requested_top_k)

            if response.retrieval_status == "empty":
                logger.warning(
                    format_log_msg(
                        module="retrieval_empty",
                        status="empty",
                        mode=response.retrieval_mode,
                        total_candidates=response.total_candidates,
                        school_id=school_context.school_id or "unspecified",
                        intent=understanding.intent,
                        sim_threshold=self.similarity_threshold,
                    )
                )

            total_timer.set_extra(mode=response.retrieval_mode, results=response.total_results)
            return response

    async def _retrieve_dense(
        self,
        understanding: QueryUnderstandingResult,
        school_context: SchoolContext,
        requested_top_k: int,
    ) -> RetrievalResponse:
        """Execute single-stream dense vector retrieval via LlamaIndex DensePolicyRetriever."""
        query_embedding = await self._embed_query(understanding.normalized_query)
        pool_size = max(requested_top_k * 4, self.candidate_pool_size)

        dense_retriever = DensePolicyRetriever(
            vector_repo=self.vector_repo,
            document_repo=self.document_repo,
            indexing_repo=self.indexing_repo,
            policy_filter=self.policy_filter,
            understanding=understanding,
            school_context=school_context,
            query_embedding=query_embedding,
            pool_size=pool_size,
            requested_top_k=requested_top_k,
            similarity_threshold=self.similarity_threshold,
            allow_retry=True,
            emit_validation_log=True,
        )

        nodes = await dense_retriever.aretrieve(QueryBundle(query_str=understanding.normalized_query))
        final_results: List[RetrievedChunk] = [
            node_with_score_to_retrieved_chunk(item) for item in nodes[:requested_top_k]
        ]
        status_str = "success" if final_results else "empty"

        logger.info(
            "Dense retrieval complete for query='%s': %d/%d valid chunks selected (status: %s)",
            sanitize_log_text(understanding.normalized_query, 120),
            len(final_results),
            dense_retriever.last_total_candidates,
            status_str,
        )

        return RetrievalResponse(
            query_understanding=understanding,
            chunks=final_results,
            total_candidates=dense_retriever.last_total_candidates,
            total_results=len(final_results),
            retrieval_status=status_str,
            retrieval_mode="dense",
            retrieved_at=current_utc_time(),
        )

    async def _retrieve_hybrid(
        self,
        understanding: QueryUnderstandingResult,
        school_context: SchoolContext,
        requested_top_k: int,
    ) -> RetrievalResponse:
        """Execute concurrent dense + BM25 retrieval via LlamaIndex QueryFusionRetriever (RRF)."""
        if not self.bm25_provider:
            raise AppException(
                message="Hybrid retrieval requested but BM25 provider is not configured or unavailable",
                error_code="BM25_PROVIDER_UNAVAILABLE",
                status_code=500,
            )

        # Embed query once; shared across initial search and any over-fetch retry
        query_embedding = await self._embed_query(understanding.normalized_query)

        dense_pool_size = max(requested_top_k * 4, self.hybrid_dense_top_k, self.candidate_pool_size)
        bm25_pool_size = max(requested_top_k * 4, self.hybrid_bm25_top_k)
        bm25_filters = build_bm25_tenant_filters(school_context)

        doc_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        tracking_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        dense_retriever = DensePolicyRetriever(
            vector_repo=self.vector_repo,
            document_repo=self.document_repo,
            indexing_repo=self.indexing_repo,
            policy_filter=self.policy_filter,
            understanding=understanding,
            school_context=school_context,
            query_embedding=query_embedding,
            pool_size=dense_pool_size,
            requested_top_k=requested_top_k,
            similarity_threshold=self.similarity_threshold,
            doc_cache=doc_cache,
            tracking_cache=tracking_cache,
            allow_retry=True,
            emit_validation_log=False,
        )
        bm25_retriever = BM25PolicyRetriever(
            bm25_provider=self.bm25_provider,
            document_repo=self.document_repo,
            indexing_repo=self.indexing_repo,
            policy_filter=self.policy_filter,
            understanding=understanding,
            school_context=school_context,
            bm25_filters=bm25_filters,
            pool_size=bm25_pool_size,
            requested_top_k=requested_top_k,
            doc_cache=doc_cache,
            tracking_cache=tracking_cache,
            allow_retry=True,
        )

        fusion_retriever = HRPolicyFusionRetriever(
            retrievers=[dense_retriever, bm25_retriever],
            similarity_top_k=requested_top_k,
            rrf_k=self.hybrid_rrf_k,
            use_async=True,
        )

        fused_nodes = await fusion_retriever.aretrieve(QueryBundle(query_str=understanding.normalized_query))
        fused_chunks: List[RetrievedChunk] = [
            node_with_score_to_retrieved_chunk(item) for item in fused_nodes
        ]
        total_candidates_evaluated = dense_retriever.last_total_candidates + bm25_retriever.last_total_candidates
        status_str = "success" if fused_chunks else "empty"

        logger.info(
            "Hybrid retrieval (QueryFusionRetriever RRF) complete for query='%s': %d fused chunks selected from %d candidates",
            sanitize_log_text(understanding.normalized_query, 120),
            len(fused_chunks),
            total_candidates_evaluated,
        )

        return RetrievalResponse(
            query_understanding=understanding,
            chunks=fused_chunks,
            total_candidates=total_candidates_evaluated,
            total_results=len(fused_chunks),
            retrieval_status=status_str,
            retrieval_mode="hybrid",
            retrieved_at=current_utc_time(),
        )

    async def _validate_dense_candidates(
        self,
        raw_ids: List[str],
        raw_docs: List[str],
        raw_metas: List[Dict[str, Any]],
        raw_dists: List[float],
        understanding: QueryUnderstandingResult,
        school_context: SchoolContext,
        doc_cache: Dict[str, Optional[Dict[str, Any]]],
        tracking_cache: Dict[str, Optional[Dict[str, Any]]],
        seen_chunk_ids: Optional[Set[str]] = None,
    ) -> Tuple[List[RetrievedChunk], Set[str]]:
        """Validate raw dense vector candidates via DensePolicyRetriever."""
        dense_retriever = DensePolicyRetriever(
            vector_repo=self.vector_repo,
            document_repo=self.document_repo,
            indexing_repo=self.indexing_repo,
            policy_filter=self.policy_filter,
            understanding=understanding,
            school_context=school_context,
            query_embedding=[],
            pool_size=max(1, len(raw_ids)),
            requested_top_k=max(1, len(raw_ids)),
            similarity_threshold=self.similarity_threshold,
            doc_cache=doc_cache,
            tracking_cache=tracking_cache,
            allow_retry=False,
            emit_validation_log=False,
        )
        raw_nodes = raw_vectors_to_nodes(raw_ids, raw_docs, raw_metas, raw_dists)
        valid_nodes, seen = await dense_retriever._validate_nodes(
            raw_nodes,
            modality="dense",
            validation_module="dense_validation",
            min_similarity=self.similarity_threshold,
            seen_chunk_ids=seen_chunk_ids,
        )
        return [node_with_score_to_retrieved_chunk(item) for item in valid_nodes], seen
