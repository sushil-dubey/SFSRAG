"""Repository layer for MongoDB embedding tracking and ChromaDB vector persistence."""

import logging
import math
from typing import Any, Dict, List, Optional, Union
from llama_index.core.schema import NodeRelationship, NodeWithScore, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.chroma import ChromaVectorStore
from pymongo import ASCENDING, IndexModel
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.asynchronous.database import AsyncDatabase

from app.db.chroma import ChromaDBService
from app.modules.chunking.schemas import DocumentChunk
from app.modules.indexing.schemas import ChunkEmbeddingRecord, DocumentIndexingRecord

logger = logging.getLogger(__name__)


def _format_iso_date(value: Any) -> str:
    """Convert datetime or date-like value to consistent ISO 8601 string; return empty string if missing."""
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, str):
        return value.strip()
    return str(value)


def serialize_chroma_metadata(
    chunk: DocumentChunk,
    embedding_model: str,
    generation: int = 1,
) -> Dict[str, Union[str, int, float, bool]]:
    """Convert chunk model attributes to strict ChromaDB-compatible scalar metadata.

    ChromaDB requires all metadata values to be str, int, float, or bool. None and
    nested dictionaries/lists are converted or omitted.
    """
    return {
        "document_id": str(chunk.document_id),
        "chunk_id": str(chunk.chunk_id),
        "chunk_index": int(chunk.chunk_index),
        "generation": int(generation),
        "school_id": chunk.school_id or "",
        "group_id": chunk.group_id or "",
        "branch_id": chunk.branch_id or "",
        "is_global": bool(chunk.is_global),
        "state": chunk.state or "",
        "staff_category": chunk.staff_category or "",
        "employment_type": chunk.employment_type or "",
        "department": chunk.department or "",
        "document_name": str(chunk.document_name),
        "document_type": str(chunk.document_type),
        "version": int(chunk.version),
        "effective_from": _format_iso_date(chunk.effective_from),
        "effective_to": _format_iso_date(chunk.effective_to),
        "page_start": int(chunk.page_start),
        "page_end": int(chunk.page_end),
        "heading": chunk.heading or "",
        "embedding_model": str(embedding_model),
    }


class IndexingRepository:
    """Manages MongoDB storage for chunk embeddings and document indexing progress."""

    def __init__(
        self,
        db: AsyncDatabase,
        embeddings_collection_name: str = "document_chunk_embeddings",
        tracking_collection_name: str = "document_indexing_tracking",
    ) -> None:
        self.embeddings_collection: AsyncCollection = db[embeddings_collection_name]
        self.tracking_collection: AsyncCollection = db[tracking_collection_name]

    async def ensure_indexes(self) -> None:
        """Create indexes on chunk_id, document_id, content_hash, and indexing_status."""
        embedding_indexes = [
            IndexModel([("chunk_id", ASCENDING)], unique=True, name="idx_chunk_emb_id_unique"),
            IndexModel([("document_id", ASCENDING)], name="idx_chunk_emb_doc_id"),
            IndexModel(
                [
                    ("chunk_id", ASCENDING),
                    ("content_hash", ASCENDING),
                    ("embedding_model", ASCENDING),
                ],
                name="idx_chunk_hash_lookup",
            ),
        ]
        tracking_indexes = [
            IndexModel([("document_id", ASCENDING)], unique=True, name="idx_tracking_doc_id_unique"),
            IndexModel([("indexing_status", ASCENDING)], name="idx_tracking_status"),
        ]

        try:
            await self.embeddings_collection.create_indexes(embedding_indexes)
            await self.tracking_collection.create_indexes(tracking_indexes)
            # Log: record MongoDB index verification
            logger.info("IndexingRepository MongoDB indexes verified.")
        except Exception as exc:
            # Log: warn if MongoDB index creation fails
            logger.warning("Could not create IndexingRepository indexes: %s", str(exc))

    async def get_chunk_embedding(
        self,
        chunk_id: str,
        content_hash: str,
        model_name: str,
    ) -> Optional[Dict[str, Any]]:
        """Find an existing embedding by chunk_id, content hash, and model name for caching."""
        return await self.embeddings_collection.find_one(
            {
                "chunk_id": chunk_id,
                "content_hash": content_hash,
                "embedding_model": model_name,
                "embedding_status": "completed",
            }
        )

    async def get_all_chunk_embeddings_for_document(self, document_id: str) -> List[Dict[str, Any]]:
        """Retrieve all cached chunk embeddings for a given document UUID."""
        cursor = self.embeddings_collection.find({"document_id": document_id})
        return await cursor.to_list(length=None)

    async def save_chunk_embedding(self, record: ChunkEmbeddingRecord) -> None:
        """Upsert a single chunk embedding record in MongoDB."""
        data = record.model_dump(mode="python")
        await self.embeddings_collection.replace_one(
            {"chunk_id": record.chunk_id},
            data,
            upsert=True,
        )

    async def save_chunk_embeddings_batch(self, records: List[ChunkEmbeddingRecord]) -> None:
        """Upsert multiple chunk embedding records into MongoDB."""
        if not records:
            return
        for rec in records:
            await self.save_chunk_embedding(rec)

    async def delete_chunk_embeddings_by_document_id(self, document_id: str) -> int:
        """Remove all chunk embedding records for a document."""
        res = await self.embeddings_collection.delete_many({"document_id": document_id})
        return res.deleted_count

    async def get_tracking_record(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve the document-level indexing tracking record."""
        return await self.tracking_collection.find_one({"document_id": document_id})

    async def get_all_active_tracking_records(self) -> List[Dict[str, Any]]:
        """Fetch all tracking records for documents with an active generation."""
        cursor = self.tracking_collection.find(
            {"active_generation": {"$gt": 0}}
        )
        return await cursor.to_list(length=1000)

    async def save_tracking_record(self, record: DocumentIndexingRecord) -> None:
        """Upsert document-level indexing status and progress."""
        data = record.model_dump(mode="python")
        await self.tracking_collection.replace_one(
            {"document_id": record.document_id},
            data,
            upsert=True,
        )

    async def delete_tracking_by_document_id(self, document_id: str) -> bool:
        """Delete indexing tracking record for a document."""
        res = await self.tracking_collection.delete_one({"document_id": document_id})
        return res.deleted_count > 0


class VectorIndexRepository:
    """Manages vector operations, metadata storage, and stale vector pruning in ChromaDB."""

    def __init__(
        self,
        chroma_service: ChromaDBService,
        collection_name: str = "hr_policy_chunks",
    ) -> None:
        self.chroma_service = chroma_service
        self.collection_name = collection_name

    def get_collection(self):
        """Retrieve or initialize the target ChromaDB vector collection."""
        return self.chroma_service.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "HR policy chunks vector embeddings"},
        )

    def get_vector_store(self) -> ChromaVectorStore:
        """Return a LlamaIndex ChromaVectorStore wrapping the target ChromaDB collection."""
        return ChromaVectorStore(chroma_collection=self.get_collection())

    def upsert_vectors(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Upsert chunk vectors and retrieval metadata via LlamaIndex ChromaVectorStore."""
        if not ids:
            return
        vector_store = self.get_vector_store()
        # Delete matching IDs first so ChromaVectorStore.add() is idempotent on re-indexing
        try:
            vector_store.delete_nodes(node_ids=ids)
        except Exception:
            pass

        nodes: List[TextNode] = []
        for i in range(len(ids)):
            meta = dict(metadatas[i]) if i < len(metadatas) and metadatas[i] else {}
            doc_id = meta.get("document_id")
            relationships = (
                {NodeRelationship.SOURCE: RelatedNodeInfo(node_id=str(doc_id))}
                if doc_id
                else {}
            )
            nodes.append(
                TextNode(
                    id_=ids[i],
                    text=documents[i] if i < len(documents) else "",
                    embedding=embeddings[i],
                    metadata=meta,
                    relationships=relationships,
                )
            )
        vector_store.add(nodes)
        # Log: record TextNode upsert count in LlamaIndex ChromaVectorStore
        logger.info(
            "Upserted %d TextNode vectors into LlamaIndex ChromaVectorStore '%s'",
            len(nodes),
            self.collection_name,
        )

    def count_generation_vectors(self, document_id: str, generation: int) -> int:
        """Return the number of vectors stored in ChromaDB for a specific document and generation."""
        collection = self.get_collection()
        try:
            results = collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            metadatas = results.get("metadatas", []) or []
            ids = results.get("ids", []) or []

            # If mock or client returned metadatas as a list of dicts
            count = 0
            gen_suffix = f"_g{generation}"
            for i, id_val in enumerate(ids):
                meta = metadatas[i] if i < len(metadatas) else None
                if isinstance(meta, dict) and meta.get("generation") is not None:
                    if meta.get("generation") == generation:
                        count += 1
                elif str(id_val).endswith(gen_suffix):
                    count += 1
            # Log: record per-generation vector count
            logger.debug(
                "Counted %d vectors in '%s' for document_id=%s generation=%d",
                count,
                self.collection_name,
                document_id,
                generation,
            )
            return count
        except Exception as exc:
            # Log: warn if counting generation vectors fails
            logger.warning("Error counting generation %d vectors for document_id=%s: %s", generation, document_id, exc)
            return 0

    def get_indexed_ids_for_generation(self, document_id: str, generation: int) -> List[str]:
        """Fetch vector IDs for a specific document and generation."""
        collection = self.get_collection()
        try:
            results = collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            ids = results.get("ids", []) or []
            metadatas = results.get("metadatas", []) or []
            target_ids: List[str] = []
            gen_suffix = f"_g{generation}"
            for i, id_val in enumerate(ids):
                meta = metadatas[i] if i < len(metadatas) else None
                if isinstance(meta, dict) and meta.get("generation") is not None:
                    if meta.get("generation") == generation:
                        target_ids.append(id_val)
                elif str(id_val).endswith(gen_suffix):
                    target_ids.append(id_val)
            return target_ids
        except Exception as exc:
            # Log: warn if querying generation vector IDs fails
            logger.warning("Could not query ChromaDB IDs for doc=%s, gen=%d: %s", document_id, generation, exc)
            return []

    def delete_generation(self, document_id: str, generation: int) -> int:
        """Delete all vectors for a specific document and generation (e.g. aborting failed run)."""
        target_ids = self.get_indexed_ids_for_generation(document_id, generation)
        if target_ids:
            self.delete_vectors(target_ids)
            # Log: record purged unactivated generation vectors
            logger.info("Purged %d unactivated vectors for document_id=%s gen=%d", len(target_ids), document_id, generation)
        return len(target_ids)

    def delete_previous_generations(self, document_id: str, active_generation: int) -> int:
        """Remove all vectors for document_id that belong to older generations than active_generation."""
        collection = self.get_collection()
        try:
            results = collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            ids = results.get("ids", []) or []
            metadatas = results.get("metadatas", []) or []
            old_ids: List[str] = []
            gen_suffix = f"_g{active_generation}"

            for i, id_val in enumerate(ids):
                meta = metadatas[i] if i < len(metadatas) else None
                if isinstance(meta, dict) and meta.get("generation") is not None:
                    if meta.get("generation") != active_generation:
                        old_ids.append(id_val)
                elif not str(id_val).endswith(gen_suffix):
                    old_ids.append(id_val)

            if old_ids:
                self.delete_vectors(old_ids)
                # Log: record purged older generation vectors
                logger.info(
                    "Purged %d older generation vector(s) for document_id=%s (active gen: %d)",
                    len(old_ids),
                    document_id,
                    active_generation,
                )
            return len(old_ids)
        except Exception as exc:
            # Log: warn if deleting older generation vectors fails
            logger.warning("Error deleting older generation vectors for document_id=%s: %s", document_id, exc)
            return 0

    def get_indexed_ids_for_document(self, document_id: str) -> List[str]:
        """Fetch all vector chunk IDs currently stored in ChromaDB for a given document_id."""
        collection = self.get_collection()
        try:
            results = collection.get(where={"document_id": document_id}, include=[])
            return results.get("ids", [])
        except Exception as exc:
            # Log: warn if querying document vector IDs fails
            logger.warning("Could not query existing ChromaDB IDs for document_id=%s: %s", document_id, exc)
            return []

    def delete_vectors(self, ids: List[str]) -> None:
        """Delete specific vector records via LlamaIndex ChromaVectorStore by their IDs."""
        if not ids:
            return
        vector_store = self.get_vector_store()
        vector_store.delete_nodes(node_ids=ids)
        # Log: record deleted stale vectors by ID
        logger.info("Deleted %d stale vectors from LlamaIndex ChromaVectorStore '%s'", len(ids), self.collection_name)

    def delete_vectors_by_document_id(self, document_id: str) -> None:
        """Purge all vector records belonging to a document from ChromaDB."""
        collection = self.get_collection()
        try:
            collection.delete(where={"document_id": document_id})
            # Log: record full document vector purge
            logger.info("Purged all vectors for document_id=%s from ChromaDB", document_id)
        except Exception as exc:
            # Log: warn if purging document vectors fails
            logger.warning("Error deleting ChromaDB vectors for document_id=%s: %s", document_id, exc)

    def count(self) -> int:
        """Return total number of vectors in the collection."""
        collection = self.get_collection()
        return collection.count()

    def query_nodes(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[NodeWithScore]:
        """Query LlamaIndex ChromaVectorStore for nearest neighbor NodeWithScore items."""
        vector_store = self.get_vector_store()
        try:
            # Log: record LlamaIndex vector query parameters
            logger.debug(
                "Querying LlamaIndex ChromaVectorStore '%s' (top_k=%d, embedding_dim=%d, filtered=%s)",
                self.collection_name,
                top_k,
                len(query_embedding),
                bool(where),
            )
            kwargs: Dict[str, Any] = {}
            if where:
                kwargs["where"] = where

            result = vector_store.query(
                VectorStoreQuery(
                    query_embedding=query_embedding,
                    similarity_top_k=max(1, top_k),
                ),
                **kwargs,
            )
            nodes = result.nodes or []
            similarities = result.similarities or []
            scored_nodes: List[NodeWithScore] = []
            for idx, node in enumerate(nodes):
                sim = float(similarities[idx]) if idx < len(similarities) and similarities[idx] is not None else 0.0
                scored_nodes.append(NodeWithScore(node=node, score=round(min(1.0, max(0.0, sim)), 4)))

            # Log: record candidate count returned by LlamaIndex ChromaVectorStore
            logger.info(
                "LlamaIndex ChromaVectorStore '%s' returned %d candidate(s) (top_k=%d)",
                self.collection_name,
                len(scored_nodes),
                top_k,
            )
            return scored_nodes
        except Exception as exc:
            # Log: record LlamaIndex ChromaVectorStore query error
            logger.error("Error querying LlamaIndex ChromaVectorStore '%s': %s", self.collection_name, exc)
            return []

    def query_vectors(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Query vectors via LlamaIndex ChromaVectorStore for nearest neighbors.

        Returns a dictionary with 'ids', 'documents', 'metadatas', and 'distances'.
        """
        scored_nodes = self.query_nodes(
            query_embedding=query_embedding,
            top_k=top_k,
            where=where,
        )
        ids = [n.node.node_id for n in scored_nodes]
        documents = [n.node.get_content() for n in scored_nodes]
        metadatas = [dict(n.node.metadata or {}) for n in scored_nodes]
        distances = [
            round(-math.log(n.score), 6) if n.score and n.score > 0 else 1.0
            for n in scored_nodes
        ]
        return {
            "ids": [ids],
            "documents": [documents],
            "metadatas": [metadatas],
            "distances": [distances],
        }
