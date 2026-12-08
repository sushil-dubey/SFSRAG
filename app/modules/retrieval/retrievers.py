"""LlamaIndex BaseRetriever implementations for Dense (ChromaDB) and BM25 (SQLite FTS5) policy retrieval."""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from app.api.dependencies import SchoolContext
from app.core.logging_utils import TimedBlock, format_log_msg
from app.modules.bm25.base import BaseBM25IndexProvider
from app.modules.bm25.schemas import BM25SearchResult
from app.modules.indexing.repository import IndexingRepository, VectorIndexRepository
from app.modules.ingestion.repository import DocumentRepository
from app.modules.retrieval.filtering import PolicyScopeFilter, _parse_date
from app.modules.retrieval.schemas import QueryUnderstandingResult, RetrievedChunk

logger = logging.getLogger(__name__)


def build_chroma_tenant_where(school_context: SchoolContext) -> Optional[Dict[str, Any]]:
    """Build a ChromaDB `where` filter aligned with PolicyScopeFilter tenant isolation."""
    r_school = (school_context.school_id or "").strip()
    r_group = (school_context.group_id or "").strip()
    r_branch = (school_context.branch_id or "").strip()
    r_state = (school_context.state or "").strip()
    r_global = bool(school_context.is_global)

    if not r_school and not r_group and not r_branch and not r_state and not r_global:
        return None

    and_clauses: List[Dict[str, Any]] = []
    if r_school:
        and_clauses.append({"school_id": {"$in": [r_school, ""]}})
    if r_group:
        and_clauses.append({"group_id": {"$in": [r_group, ""]}})

    positive_or: List[Dict[str, Any]] = [{"is_global": True}]
    if r_school:
        positive_or.append({"school_id": r_school})
    if r_group:
        positive_or.append({"group_id": r_group})
    if r_branch:
        positive_or.append({"branch_id": r_branch})
    if r_state:
        for variant in dict.fromkeys([r_state, r_state.lower(), r_state.title()]):
            positive_or.append({"state": variant})

    and_clauses.append(positive_or[0] if len(positive_or) == 1 else {"$or": positive_or})
    return and_clauses[0] if len(and_clauses) == 1 else {"$and": and_clauses}


def build_bm25_tenant_filters(school_context: SchoolContext) -> Dict[str, Any]:
    """Build SQLite BM25 metadata filter dictionary from SchoolContext."""
    bm25_filters: Dict[str, Any] = {}
    if school_context.school_id:
        bm25_filters["school_id"] = school_context.school_id
    if school_context.group_id:
        bm25_filters["group_id"] = school_context.group_id
    if school_context.branch_id:
        bm25_filters["branch_id"] = school_context.branch_id
    if school_context.state:
        bm25_filters["state"] = school_context.state
    if school_context.is_global:
        bm25_filters["is_global"] = True
    return bm25_filters


def raw_vectors_to_nodes(
    raw_ids: List[str],
    raw_docs: List[str],
    raw_metas: List[Dict[str, Any]],
    raw_dists: List[float],
) -> List[NodeWithScore]:
    """Convert raw ChromaDB vector query lists into LlamaIndex NodeWithScore items."""
    nodes: List[NodeWithScore] = []
    for i, vector_id in enumerate(raw_ids):
        meta = dict(raw_metas[i]) if i < len(raw_metas) and raw_metas[i] else {}
        content = raw_docs[i] if i < len(raw_docs) and raw_docs[i] is not None else ""
        dist = raw_dists[i] if i < len(raw_dists) and raw_dists[i] is not None else 0.5
        sim = round(min(1.0, max(0.0, 1.0 / (1.0 + max(0.0, float(dist))))), 4)
        nodes.append(
            NodeWithScore(
                node=TextNode(id_=str(vector_id), text=content, metadata=meta),
                score=sim,
            )
        )
    return nodes


def _parse_heading_path(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(p) for p in raw]
    if isinstance(raw, str) and raw.strip():
        return [p.strip() for p in raw.split(" > ") if p.strip()]
    return []


def node_with_score_to_retrieved_chunk(item: NodeWithScore) -> RetrievedChunk:
    """Convert a validated LlamaIndex NodeWithScore into a RetrievedChunk schema."""
    meta = dict(item.node.metadata or {})
    chunk_id = str(meta.get("chunk_id") or item.node.node_id)
    similarity = round(min(1.0, max(0.0, float(meta.get("similarity_score") or 0.0))), 4)

    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=str(meta.get("document_id") or ""),
        document_name=str(meta.get("document_name") or "Unknown Policy"),
        document_type=str(meta.get("document_type") or "policy"),
        version=int(meta.get("version") or 1),
        content=item.node.get_content(),
        heading=meta.get("heading") or None,
        heading_path=_parse_heading_path(meta.get("heading_path")),
        page_start=int(meta.get("page_start") or 1),
        page_end=int(meta.get("page_end") or 1),
        similarity_score=similarity,
        school_id=meta.get("school_id") or None,
        group_id=meta.get("group_id") or None,
        branch_id=meta.get("branch_id") or None,
        effective_from=_parse_date(meta.get("effective_from")),
        effective_to=_parse_date(meta.get("effective_to")),
        retrieval_mode=meta.get("retrieval_mode"),
        dense_score=meta.get("dense_score"),
        dense_rank=meta.get("dense_rank"),
        bm25_score=meta.get("bm25_score"),
        bm25_rank=meta.get("bm25_rank"),
        rrf_score=meta.get("rrf_score"),
    )


class _BasePolicyRetriever(BaseRetriever):
    """Shared base retriever providing authoritative MongoDB validation for candidate nodes."""

    def __init__(
        self,
        document_repo: DocumentRepository,
        indexing_repo: IndexingRepository,
        policy_filter: PolicyScopeFilter,
        understanding: QueryUnderstandingResult,
        school_context: SchoolContext,
        pool_size: int,
        requested_top_k: int,
        doc_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        tracking_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        allow_retry: bool = True,
    ) -> None:
        super().__init__()
        self.document_repo = document_repo
        self.indexing_repo = indexing_repo
        self.policy_filter = policy_filter
        self.understanding = understanding
        self.school_context = school_context
        self.pool_size = max(1, pool_size)
        self.requested_top_k = max(1, requested_top_k)
        self.doc_cache = doc_cache if doc_cache is not None else {}
        self.tracking_cache = tracking_cache if tracking_cache is not None else {}
        self.allow_retry = allow_retry
        self.last_total_candidates: int = 0

    async def _validate_nodes(
        self,
        raw_nodes: List[NodeWithScore],
        modality: str,
        validation_module: str,
        min_similarity: float = 0.0,
        seen_chunk_ids: Optional[Set[str]] = None,
    ) -> Tuple[List[NodeWithScore], Set[str]]:
        """Validate candidate nodes against MongoDB lifecycle, generation, tenant, and employee rules."""
        valid_nodes: List[NodeWithScore] = []
        seen = seen_chunk_ids if seen_chunk_ids is not None else set()
        total_evaluated = len(raw_nodes)
        rejection_counts: Dict[str, int] = {
            "doc_not_found": 0,
            "lifecycle_inactive": 0,
            "generation_mismatch": 0,
            "tenant_scope_mismatch": 0,
            "employee_applicability_mismatch": 0,
            "below_similarity_threshold": 0,
        }
        candidate_school_ids: Set[str] = set()

        for item in raw_nodes:
            meta = dict(item.node.metadata or {})
            chunk_id = str(meta.get("chunk_id") or item.node.node_id)
            if chunk_id in seen:
                continue

            doc_id = meta.get("document_id")
            if not doc_id:
                continue

            similarity_score = (
                round(min(1.0, max(0.0, float(item.score or 0.0))), 4)
                if modality == "dense"
                else 0.0
            )
            if modality == "dense" and similarity_score < min_similarity:
                rejection_counts["below_similarity_threshold"] += 1
                continue

            if doc_id not in self.doc_cache:
                self.doc_cache[doc_id] = await self.document_repo.get_by_id(doc_id)
            doc_record = self.doc_cache[doc_id]
            if not doc_record:
                rejection_counts["doc_not_found"] += 1
                logger.debug("Rejected %s candidate %s: document %s not found", modality, chunk_id, doc_id)
                continue

            is_active, status_reason = self.policy_filter.is_policy_active(
                doc_record, as_of_date=self.understanding.as_of_date
            )
            if not is_active:
                rejection_counts["lifecycle_inactive"] += 1
                logger.debug("Rejected %s candidate %s: %s", modality, chunk_id, status_reason)
                continue

            if doc_id not in self.tracking_cache:
                self.tracking_cache[doc_id] = await self.indexing_repo.get_tracking_record(doc_id)
            tracking_record = self.tracking_cache[doc_id]

            is_gen_valid, gen_reason = self.policy_filter.is_generation_active(
                doc_id=doc_id,
                candidate_generation=meta.get("generation", 1),
                tracking_record=tracking_record,
            )
            if not is_gen_valid:
                rejection_counts["generation_mismatch"] += 1
                logger.debug("Rejected %s candidate %s: %s", modality, chunk_id, gen_reason)
                continue

            if not self.policy_filter.is_tenant_scope_applicable(meta, self.school_context):
                rejection_counts["tenant_scope_mismatch"] += 1
                cand_school = meta.get("school_id") or doc_record.get("school_id")
                if cand_school:
                    candidate_school_ids.add(str(cand_school))
                logger.debug("Rejected %s candidate %s: tenant scope mismatch", modality, chunk_id)
                continue

            if not self.policy_filter.is_employee_applicable(meta, self.understanding.employee_context):
                rejection_counts["employee_applicability_mismatch"] += 1
                logger.debug("Rejected %s candidate %s: employee applicability mismatch", modality, chunk_id)
                continue

            enriched_meta = {
                **meta,
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "document_name": meta.get("document_name") or doc_record.get("document_name", "Unknown Policy"),
                "document_type": meta.get("document_type") or doc_record.get("document_type", "policy"),
                "version": int(meta.get("version") or doc_record.get("version", 1)),
                "heading": meta.get("heading") or None,
                "heading_path": _parse_heading_path(meta.get("heading_path")),
                "page_start": int(meta.get("page_start") or 1),
                "page_end": int(meta.get("page_end") or 1),
                "similarity_score": similarity_score,
                "dense_score": similarity_score if modality == "dense" else None,
                "dense_rank": (len(valid_nodes) + 1) if modality == "dense" else None,
                "bm25_score": meta.get("bm25_score") if modality == "bm25" else None,
                "bm25_rank": meta.get("bm25_rank") if modality == "bm25" else None,
                "school_id": meta.get("school_id") or doc_record.get("school_id"),
                "group_id": meta.get("group_id") or doc_record.get("group_id"),
                "branch_id": meta.get("branch_id") or doc_record.get("branch_id"),
                "effective_from": meta.get("effective_from") or doc_record.get("effective_from"),
                "effective_to": meta.get("effective_to") or doc_record.get("effective_to"),
                "retrieval_mode": modality,
            }
            seen.add(chunk_id)
            valid_nodes.append(
                NodeWithScore(
                    node=TextNode(id_=chunk_id, text=item.node.get_content(), metadata=enriched_meta),
                    score=similarity_score if modality == "dense" else float(item.score or 0.0),
                )
            )

        if total_evaluated > 0:
            rejection_details = {k: v for k, v in rejection_counts.items() if v > 0}
            top_score = max((float(n.score or 0.0) for n in valid_nodes), default=None)
            score_kw = (
                {"top_sim": f"{top_score:.4f}"}
                if (top_score is not None and modality == "dense")
                else ({"top_bm25": f"{top_score:.4f}"} if top_score is not None else {})
            )
            logger.info(
                format_log_msg(
                    module=validation_module,
                    status="completed",
                    evaluated=total_evaluated,
                    valid_chunks=len(valid_nodes),
                    rejected=total_evaluated - len(valid_nodes),
                    rejections=json.dumps(rejection_details) if rejection_details else "none",
                    query_school=self.school_context.school_id or "unspecified",
                    candidate_schools=list(candidate_school_ids)[:5] if candidate_school_ids else "[]",
                    **score_kw,
                )
            )

        return valid_nodes, seen

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return asyncio.run(self._aretrieve(query_bundle))


class DensePolicyRetriever(_BasePolicyRetriever):
    """LlamaIndex BaseRetriever wrapping ChromaVectorStore search and authoritative MongoDB validation."""

    def __init__(
        self,
        vector_repo: VectorIndexRepository,
        document_repo: DocumentRepository,
        indexing_repo: IndexingRepository,
        policy_filter: PolicyScopeFilter,
        understanding: QueryUnderstandingResult,
        school_context: SchoolContext,
        query_embedding: List[float],
        pool_size: int,
        requested_top_k: int,
        similarity_threshold: float = 0.0,
        doc_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        tracking_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        allow_retry: bool = True,
        emit_validation_log: bool = True,
    ) -> None:
        super().__init__(
            document_repo=document_repo,
            indexing_repo=indexing_repo,
            policy_filter=policy_filter,
            understanding=understanding,
            school_context=school_context,
            pool_size=pool_size,
            requested_top_k=requested_top_k,
            doc_cache=doc_cache,
            tracking_cache=tracking_cache,
            allow_retry=allow_retry,
        )
        self.vector_repo = vector_repo
        self.query_embedding = query_embedding
        self.similarity_threshold = max(0.0, min(1.0, float(similarity_threshold)))
        self.emit_validation_log = emit_validation_log
        self.last_where_filter = build_chroma_tenant_where(school_context)

    def _query_raw_nodes(self, pool_size: int) -> List[NodeWithScore]:
        """Synchronously fetch nearest neighbor NodeWithScore candidates from vector store."""
        with TimedBlock(logger, "dense_retrieval") as d_timer:
            with TimedBlock(logger, "vector_search") as v_timer:
                if isinstance(self.vector_repo, VectorIndexRepository):
                    nodes = self.vector_repo.query_nodes(
                        query_embedding=self.query_embedding,
                        top_k=pool_size,
                        where=self.last_where_filter,
                    )
                else:
                    # Compatibility path for unit-test MagicMock stubs implementing query_vectors()
                    query_res = self.vector_repo.query_vectors(
                        query_embedding=self.query_embedding,
                        top_k=pool_size,
                        where=self.last_where_filter,
                    )
                    nodes = raw_vectors_to_nodes(
                        raw_ids=query_res.get("ids", [[]])[0],
                        raw_docs=query_res.get("documents", [[]])[0],
                        raw_metas=query_res.get("metadatas", [[]])[0],
                        raw_dists=query_res.get("distances", [[]])[0],
                    )
                v_timer.set_extra(candidates=len(nodes), filtered=bool(self.last_where_filter))
                d_timer.set_extra(candidates=len(nodes), filtered=bool(self.last_where_filter))
                return nodes

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        raw_nodes = await asyncio.to_thread(self._query_raw_nodes, self.pool_size)
        self.last_total_candidates = len(raw_nodes)

        async def _run_validation() -> List[NodeWithScore]:
            valid_nodes, seen_ids = await self._validate_nodes(
                raw_nodes,
                modality="dense",
                validation_module="dense_validation",
                min_similarity=self.similarity_threshold,
            )
            if (
                self.allow_retry
                and len(valid_nodes) < self.requested_top_k
                and self.vector_repo.count() > self.pool_size
            ):
                secondary_pool = min(self.pool_size * 2, 100)
                logger.info(
                    "Over-fetching retry: expanding dense candidate pool from %d to %d (current valid: %d)",
                    self.pool_size,
                    secondary_pool,
                    len(valid_nodes),
                )
                retry_nodes = await asyncio.to_thread(self._query_raw_nodes, secondary_pool)
                self.last_total_candidates = max(self.last_total_candidates, len(retry_nodes))
                more_nodes, _ = await self._validate_nodes(
                    retry_nodes,
                    modality="dense",
                    validation_module="dense_validation",
                    min_similarity=self.similarity_threshold,
                    seen_chunk_ids=seen_ids,
                )
                valid_nodes.extend(more_nodes)
            return valid_nodes

        if self.emit_validation_log:
            with TimedBlock(logger, "mongo_validation") as timer:
                valid_nodes = await _run_validation()
                timer.set_extra(candidates=self.last_total_candidates, valid_chunks=len(valid_nodes))
        else:
            valid_nodes = await _run_validation()

        valid_nodes.sort(key=lambda item: float(item.score or 0.0), reverse=True)
        for rank_idx, item in enumerate(valid_nodes, start=1):
            item.node.metadata["dense_rank"] = rank_idx
        return valid_nodes


class BM25PolicyRetriever(_BasePolicyRetriever):
    """LlamaIndex BaseRetriever wrapping SQLite FTS5 BM25 search and authoritative MongoDB validation."""

    def __init__(
        self,
        bm25_provider: BaseBM25IndexProvider,
        document_repo: DocumentRepository,
        indexing_repo: IndexingRepository,
        policy_filter: PolicyScopeFilter,
        understanding: QueryUnderstandingResult,
        school_context: SchoolContext,
        bm25_filters: Optional[Dict[str, Any]],
        pool_size: int,
        requested_top_k: int,
        doc_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        tracking_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        allow_retry: bool = True,
    ) -> None:
        super().__init__(
            document_repo=document_repo,
            indexing_repo=indexing_repo,
            policy_filter=policy_filter,
            understanding=understanding,
            school_context=school_context,
            pool_size=pool_size,
            requested_top_k=requested_top_k,
            doc_cache=doc_cache,
            tracking_cache=tracking_cache,
            allow_retry=allow_retry,
        )
        self.bm25_provider = bm25_provider
        self.bm25_filters = bm25_filters or {}

    def _query_raw_bm25_nodes(self, query: str, pool_size: int) -> List[NodeWithScore]:
        with TimedBlock(logger, "bm25_retrieval") as timer:
            results: List[BM25SearchResult] = self.bm25_provider.search(
                query=query,
                top_k=pool_size,
                filters=self.bm25_filters,
            )
            raw_matches = getattr(self.bm25_provider, "last_raw_matches", len(results))
            timer.set_extra(candidates=len(results), raw_fts_matches=raw_matches)
            return [
                NodeWithScore(
                    node=TextNode(
                        id_=res.chunk_id,
                        text=res.content,
                        metadata={
                            "chunk_id": res.chunk_id,
                            "document_id": res.document_id,
                            "generation": res.generation,
                            "document_name": res.document_name,
                            "document_type": res.document_type,
                            "version": res.version,
                            "heading": res.heading,
                            "heading_path": res.heading_path,
                            "page_start": res.page_start,
                            "page_end": res.page_end,
                            "school_id": res.school_id,
                            "group_id": res.group_id,
                            "branch_id": res.branch_id,
                            "state": res.state,
                            "is_global": res.is_global,
                            "staff_category": res.staff_category,
                            "employment_type": res.employment_type,
                            "department": res.department,
                            "effective_from": res.effective_from,
                            "effective_to": res.effective_to,
                            "bm25_score": res.bm25_score,
                            "bm25_rank": res.bm25_rank,
                        },
                    ),
                    score=float(res.bm25_score),
                )
                for res in results
            ]

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        raw_nodes = await asyncio.to_thread(
            self._query_raw_bm25_nodes, query_bundle.query_str, self.pool_size
        )
        self.last_total_candidates = len(raw_nodes)
        valid_nodes, seen_ids = await self._validate_nodes(
            raw_nodes,
            modality="bm25",
            validation_module="bm25_validation",
        )

        total_matching = self.bm25_provider.count(filters=self.bm25_filters)
        if self.allow_retry and len(valid_nodes) < self.requested_top_k and total_matching > self.pool_size:
            secondary_pool = min(self.pool_size * 3, 100)
            logger.info(
                "BM25 over-fetching retry: expanding candidate pool from %d to %d (current valid: %d)",
                self.pool_size,
                secondary_pool,
                len(valid_nodes),
            )
            retry_nodes = await asyncio.to_thread(
                self._query_raw_bm25_nodes, query_bundle.query_str, secondary_pool
            )
            self.last_total_candidates += len(retry_nodes)
            more_nodes, _ = await self._validate_nodes(
                retry_nodes,
                modality="bm25",
                validation_module="bm25_validation",
                seen_chunk_ids=seen_ids,
            )
            valid_nodes.extend(more_nodes)

        valid_nodes.sort(key=lambda item: float(item.score or 0.0), reverse=True)
        for rank_idx, item in enumerate(valid_nodes, start=1):
            item.node.metadata["bm25_rank"] = rank_idx
        return valid_nodes
