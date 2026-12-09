# HR Policy RAG — Project Overview, Tech Stack & API Reference

## 1. Overall Idea of the Project

**HR Policy RAG** is a multi-tenant **Retrieval-Augmented Generation (RAG)** platform built for educational networks (trusts/groups, schools, campuses/branches, and state jurisdictions). It enables HR teams and staff to upload HR policy PDFs, process them through a deterministic, auditable pipeline, and ask natural-language questions that return **strictly grounded answers with verified page-level citations**.

### Core Goals
- **Zero-Hallucination Grounding**: Answers are generated exclusively from retrieved policy text, with every claim backed by validated `[Source N]` citations.
- **Multi-Tenant & Hierarchical Scoping**: Policies are scoped by `is_global`, `group_id`, `school_id`, `branch_id`, and `state`, plus employee applicability (`staff_category`, `employment_type`, `department`) and effective dates (`effective_from`, `effective_to`).
- **Modular Monolith Architecture**: Runs as a single FastAPI process with strict module boundaries under `app/modules/`, communicating via immutable Pydantic contracts.
- **Reproducible & Auditable Pipeline**: Every stage (upload, extraction, cleaning, chunking, embedding, indexing) is persisted in MongoDB so vector/BM25 indexes can be rebuilt at any time.

### End-to-End Pipeline Flow
```text
PDF Upload ──> Extraction (PyMuPDF4LLM) ──> Cleaning & Normalization ──> Heading-Aware Chunking
                                                                                  │
   ┌──────────────────────────────────────────────────────────────────────────────┘
   ▼
Dual Indexing (Azure OpenAI Embeddings → ChromaDB + Full-Text → SQLite FTS5 BM25)
   │
   ▼
Query Understanding ──> Hybrid Retrieval (Dense + BM25 + RRF) ──> MongoDB Scoping Validation
   │
   ▼
Deterministic Reranking ──> Token-Budgeted Context Assembly ──> Grounded LLM Answer + Citation Check
```

---

## 2. Project Modules (What Each Module Does)

All domain modules live under `app/modules/`:

- **`ingestion`**: Handles PDF file uploads, SHA-256 hash deduplication, local file persistence, MongoDB document registration, paginated listing/filtering, and cascading deletion across MongoDB, ChromaDB, and SQLite BM25.
- **`extraction`**: Synchronously extracts raw page-level Markdown and page boundaries from uploaded PDFs using `PyMuPDF4LLM`, storing results in `document_extractions`.
- **`processing`**: Performs rule-based text cleaning and normalization—stripping repeated headers, footers, and page noise while preserving tables, headings, and lists (`document_processed_content`).
- **`chunking`**: Splits normalized text into heading-aware semantic chunks with recursive fallback and repeated table headers. Uses `tiktoken` (`cl100k_base`) for token sizing and attaches 22 metadata fields (breadcrumbs, source pages, tenant scope, employee applicability).
- **`indexing`**: Generates 1536-dimensional embeddings via Azure OpenAI (`text-embedding-3-small`) with SHA-256 content-hash caching in MongoDB (`document_chunk_embeddings`). Writes generation-scoped vectors to ChromaDB and chunks to SQLite BM25, activating new generations atomically only after count verification.
- **`bm25`**: Provides a persistent SQLite FTS5 full-text search index (`fts5_index.db`) with Porter stemming and WAL mode, supporting generation-aware queries and full rebuilds from MongoDB.
- **`retrieval`**: Performs deterministic query understanding (normalization, HR intent classification, keyword extraction, employee context), executes concurrent Dense + BM25 search merged via Reciprocal Rank Fusion (RRF), and enforces authoritative MongoDB validation (status, effective dates, active generation, school hierarchy, employee applicability).
- **`reranking`**: Scores and orders validated chunks using `DeterministicV1Reranker` (combining semantic similarity, lexical coverage/density, and heading breadcrumb alignment) behind a replaceable `BaseReranker` interface.
- **`context`**: Deduplicates near-identical chunks, enforces strict `tiktoken` token budgets without truncating chunks mid-sentence or mid-table, formats `[Source N]` headers, and builds a structured `source_manifest`.
- **`generation`**: Handles greetings via fast-path, defends against prompt injection by treating context as untrusted data, generates grounded answers via Azure OpenAI (`gpt-4o`, temperature `0.0`), strips any fabricated citation tags, and flags `insufficient_evidence` or `conflicting_evidence`.
- **`evaluation`**: Benchmarks retrieval (Precision@K, Recall@K, MRR, nDCG@K) and answer/citation quality against versioned datasets (`data/evaluation/dataset_v1.json`) via CLI, exporting JSON and CSV reports.
- **`frontend` (Streamlit UI)**: A 4-page web interface (`Ask HR Policy`, `Document Management`, `Retrieval Inspector`, `Evaluation Dashboard`) that communicates with the FastAPI backend over HTTP.

---

## 3. Technologies Used & Why We Chose Them

| Technology | Role in Project | Why We Used It |
| :--- | :--- | :--- |
| **FastAPI + Pydantic v2** | REST API framework, request/response validation, OpenAPI docs, `Depends()` DI | High async throughput, strict typed contracts (`ApiResponse[T]`, `ErrorResponse`), and automatic schema validation without boilerplate. |
| **Modular Monolith (Native SDKs)** | Core application architecture | Avoids microservice network latency and deployment overhead while keeping clean domain boundaries. Deliberately avoids heavy wrapper frameworks (like LangChain) in the core pipeline for full deterministic control and debuggability. |
| **MongoDB (`pymongo` Async API)** | Authoritative Source of Truth | Stores full policy text, version history, audit timestamps, embedding cache, and active index generations with strong consistency and flexible metadata schemas. |
| **ChromaDB (`PersistentClient`)** | Local semantic vector database | Zero-ops persistent vector store for 1536-dim cosine similarity search with metadata filtering; completely rebuildable from MongoDB if needed. |
| **SQLite FTS5 (`bm25` module)** | Persistent lexical/keyword search index | Native, zero-dependency full-text search with Porter stemming (`porter unicode61`) and WAL mode for fast concurrent reads. |
| **Hybrid Retrieval (Dense + BM25 + RRF)** | Combined semantic + keyword search | **See Section 4 below** for why the hybrid approach is used over dense-only or keyword-only search. |
| **PyMuPDF / PyMuPDF4LLM** | PDF-to-Markdown extraction | Fast, reliable extraction that preserves Markdown tables, headings, and exact page boundaries needed for accurate citations. |
| **Tiktoken (`cl100k_base`)** | Token counting | Exact token measurement for chunking (`500` target / `700` max tokens) and strict context budget enforcement (`2000` default tokens) so clauses are never cut mid-table or mid-sentence. |
| **Azure OpenAI (`text-embedding-3-small`, `gpt-4o`)** | Embeddings & grounded answer generation | Enterprise-grade 1536-dim embeddings and deterministic (`temperature=0.0`) reasoning with strict JSON/structured output adherence. |
| **Streamlit + `httpx`** | Internal web UI & evaluation dashboard | Rapidly delivers a clean multi-page UI for uploading policies, inspecting retrieval scores, and viewing evaluation metrics. |
| **Pytest + `pytest-asyncio`** | Automated test suite | Clean async testing with isolated temporary ChromaDB directories and mocked/live MongoDB verification. |

---

## 4. Why We Used the Hybrid Approach (Dense + BM25 + RRF)

Relying on **only** dense vector search or **only** keyword search creates blind spots in HR policy Q&A:

1. **Why Dense Vector Search Alone Isn't Enough**:
   - Dense embeddings (`text-embedding-3-small`) are great at capturing **semantic meaning and synonyms** (e.g., matching *"maternity time off"* to *"parental leave entitlement"*).
   - However, dense vectors can dilute **exact identifiers, acronyms, policy codes, and numbers** (e.g., *"Form 16"*, *"Section 80C"*, *"12 days casual leave"*, *"CL/SL"*).
2. **Why BM25 Keyword Search Alone Isn't Enough**:
   - SQLite FTS5 BM25 excels at **exact lexical matches** and Porter-stemmed terms.
   - However, it misses queries phrased differently from the policy wording (e.g., *"Can I carry forward unused holidays?"* vs. *"Accumulation of Earned Leave"*).
3. **Why Reciprocal Rank Fusion (RRF)**:
   - In `RETRIEVAL_MODE="hybrid"`, `RetrievalService` runs Dense search and BM25 search **concurrently** (`asyncio.gather` + `asyncio.to_thread`).
   - Dense cosine similarity scores and BM25 scores are on completely different scales, so they cannot be naively added together.
   - **RRF** merges both ranked lists using only their ranks:
     $$\text{RRF}_{\text{score}}(d) = \sum_{i \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_i(d)} \quad (k = 60 \text{ by default})$$
   - Chunks appearing near the top of **both** lists are boosted, while strong exact matches from BM25 and strong semantic matches from ChromaDB both surface reliably. Both streams still pass through **authoritative MongoDB validation** (status, dates, active generation, tenant scope).

---

## 5. APIs Overview

All endpoints are prefixed with `/api/v1` (except root if any). Successful responses wrap payloads in `ApiResponse[T]`:
```json
{
  "success": true,
  "message": "Operation completed successfully",
  "data": { ... },
  "timestamp": "2026-12-08T06:53:00.000000Z"
}
```
Errors return `ErrorResponse` (`success: false`, `error_code`, `message`, `details`, `timestamp`).

### Common School Scoping Headers (Used by Query Endpoints)
Query endpoints (`/query/retrieve`, `/query/context`, `/query/answer`) accept optional scoping headers via `SchoolContext`:
- `X-School-ID`: School identifier (e.g., `dps-bangalore-east`)
- `X-Group-ID`: Educational trust/group identifier (e.g., `dps-society`)
- `X-Branch-ID`: Campus/branch identifier (e.g., `branch-01`)
- `X-State`: Geographical state (e.g., `Karnataka`)
- `X-Is-Global`: Boolean flag (`true`/`false`)

---

### 5.1 Health Check

#### `GET /api/v1/health`
- **What it does**: Checks readiness and latency of MongoDB and ChromaDB.
- **Input**: None.
- **Output (`HealthResponse`)**: Overall status (`healthy` or `degraded`), app info, and per-service health details.
- **Example Output**:
```json
{
  "status": "healthy",
  "app_name": "HR Policy RAG API",
  "environment": "development",
  "version": "0.1.0",
  "services": {
    "mongodb": { "status": "healthy", "latency_ms": 4.12, "details": { "database": "hr_policy_rag" } },
    "chromadb": { "status": "healthy", "latency_ms": 1.05, "details": { "persist_directory": "./data/chroma" } }
  },
  "timestamp": "2026-12-08T06:53:00Z"
}
```

---

### 5.2 Document Ingestion & Management

#### `POST /api/v1/documents/upload`
- **What it does**: Uploads a PDF (`multipart/form-data`), validates format/size (max 25 MB), computes SHA-256 hash, saves the file locally, and registers metadata in MongoDB. Requires at least one scope (`school_id`, `group_id`, `state`, or `is_global=true`).
- **Input (`multipart/form-data`)**:
  - `file` (required, PDF file)
  - Optional form fields: `school_id`, `group_id`, `branch_id`, `is_global` (`false`), `state`, `document_type` (`"policy"`), `version` (`1`), `effective_from`, `effective_to`, `staff_category`, `employment_type`, `department`, `document_name`.
- **Example Input (`curl`)**:
```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@leave_policy.pdf" \
  -F "school_id=dps-blr-01" \
  -F "group_id=dps-society" \
  -F "state=Karnataka" \
  -F "document_type=leave_policy" \
  -F "document_name=Leave Policy 2026"
```
- **Example Output (`201 Created`)**:
```json
{
  "success": true,
  "message": "Document uploaded and registered successfully",
  "data": {
    "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
    "document_name": "Leave Policy 2026",
    "file_size_bytes": 245120,
    "file_hash": "e3b0c44298fc1c149afbf4c8996fb924...",
    "school_id": "dps-blr-01",
    "group_id": "dps-society",
    "state": "Karnataka",
    "is_global": false,
    "document_type": "leave_policy",
    "version": 1,
    "status": "uploaded",
    "processing_status": "pending",
    "uploaded_at": "2026-12-08T06:55:00Z"
  },
  "timestamp": "2026-12-08T06:55:00Z"
}
```

#### `GET /api/v1/documents`
- **What it does**: Lists ingested documents with optional filtering and pagination.
- **Input (Query Params)**: `school_id`, `group_id`, `branch_id`, `is_global`, `state`, `document_type`, `status`, `processing_status`, `page` (default `1`), `page_size` (default `20`, max `100`).
- **Example Input**: `GET /api/v1/documents?school_id=dps-blr-01&page=1&page_size=10`
- **Example Output**:
```json
{
  "success": true,
  "message": "Documents retrieved successfully",
  "data": {
    "items": [
      {
        "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
        "document_name": "Leave Policy 2026",
        "status": "ready",
        "processing_status": "completed",
        "version": 1
      }
    ],
    "total": 1,
    "page": 1,
    "page_size": 10,
    "total_pages": 1
  },
  "timestamp": "2026-12-08T06:56:00Z"
}
```

#### `GET /api/v1/documents/{document_id}`
- **What it does**: Retrieves metadata and lifecycle status for a single document.
- **Input**: Path param `document_id`.
- **Output**: `ApiResponse[DocumentResponse]` with full document metadata.

#### `DELETE /api/v1/documents/{document_id}`
- **What it does**: Deletes the document record, its physical PDF, and cascades cleanup to extractions, processed text, chunks, embeddings, ChromaDB vectors, and SQLite BM25.
- **Input**: Path param `document_id`.
- **Example Output**:
```json
{
  "success": true,
  "message": "Document '40658a61-5c54-47ba-840e-1bae8772155d' and stored file successfully deleted",
  "data": { "document_id": "40658a61-5c54-47ba-840e-1bae8772155d", "deleted": true },
  "timestamp": "2026-12-08T06:57:00Z"
}
```

---

### 5.3 Extraction, Processing & Chunking Pipeline

#### `POST /api/v1/documents/{document_id}/extract`
- **What it does**: Synchronously extracts page-level Markdown from the stored PDF using `PyMuPDF4LLM`.
- **Input**: Path param `document_id`.
- **Example Output**:
```json
{
  "success": true,
  "message": "PDF content successfully extracted",
  "data": {
    "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
    "document_name": "Leave Policy 2026",
    "total_pages": 12,
    "extracted_pages_count": 12,
    "total_characters": 18420,
    "extraction_status": "completed",
    "extracted_at": "2026-12-08T06:58:00Z"
  }
}
```

#### `GET /api/v1/documents/{document_id}/extraction`
- **What it does**: Returns the full page-by-page extracted Markdown content (`DocumentExtractionResult`).

#### `POST /api/v1/documents/{document_id}/process`
- **What it does**: Cleans and normalizes extracted Markdown (removes repeated headers/footers and noise while preserving tables and structure).
- **Input**: Path param `document_id`.
- **Example Output**:
```json
{
  "success": true,
  "message": "Document content successfully cleaned and normalized",
  "data": {
    "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
    "source_extraction_id": "ext-1234",
    "total_pages": 12,
    "processed_pages_count": 12,
    "total_characters": 17100,
    "processing_status": "completed",
    "processed_at": "2026-12-08T06:59:00Z"
  }
}
```

#### `GET /api/v1/documents/{document_id}/processed`
- **What it does**: Retrieves the cleaned page-level text and detected structural metadata (`DocumentProcessedResult`).

#### `POST /api/v1/documents/{document_id}/chunk`
- **What it does**: Splits cleaned content into heading-aware semantic chunks with `tiktoken` token counting and rich metadata.
- **Input**: Path param `document_id`.
- **Example Output**:
```json
{
  "success": true,
  "message": "Document content successfully chunked",
  "data": {
    "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
    "total_chunks": 24,
    "total_tokens": 9450,
    "chunking_status": "completed"
  }
}
```

#### `GET /api/v1/documents/{document_id}/chunks`
- **What it does**: Returns paginated chunks (`page`, `page_size`) with `heading_path`, `page_start`, `page_end`, and scoping metadata.

---

### 5.4 Vector & BM25 Indexing

#### `POST /api/v1/documents/{document_id}/index`
- **What it does**: Generates Azure OpenAI embeddings (`text-embedding-3-small`, cached by content hash in MongoDB), writes generation-scoped vectors to ChromaDB and chunks to SQLite BM25, verifies counts, and atomically activates the new generation.
- **Input**: Path param `document_id`.
- **Example Output**:
```json
{
  "success": true,
  "message": "Document content successfully embedded and indexed",
  "data": {
    "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
    "total_chunks": 24,
    "embedded_chunks": 24,
    "indexed_chunks": 24,
    "failed_chunks": 0,
    "active_generation": 1,
    "embedding_model": "text-embedding-3-small",
    "indexing_status": "indexed",
    "last_indexed_at": "2026-12-08T07:00:00Z",
    "error_message": null
  }
}
```

#### `GET /api/v1/documents/{document_id}/index-status`
- **What it does**: Retrieves current embedding and vector indexing progress/status (`IndexingStatusResponse`).

#### `POST /api/v1/documents/rebuild-bm25`
- **What it does**: Reconstructs the SQLite FTS5 BM25 index from authoritative MongoDB chunks for active generations.
- **Input**: Optional query param `document_id` (if omitted, rebuilds all active documents).
- **Example Output**:
```json
{
  "success": true,
  "message": "BM25 index rebuilt successfully (24 chunks indexed)",
  "data": { "document_id": null, "rebuilt_chunks": 24 }
}
```

---

### 5.5 Query, Retrieval, Context & Grounded Answering

#### `POST /api/v1/query/retrieve`
- **What it does**: Runs query understanding, executes Dense or Hybrid (Dense + BM25 + RRF) retrieval, validates candidates against MongoDB (policy status, effective dates, active generation, tenant scope, employee applicability), and returns ranked chunks.
- **Headers**: `X-School-ID`, `X-Group-ID`, `X-Branch-ID`, `X-State`, `X-Is-Global` (all optional).
- **Example Input**:
```json
{
  "question": "How many casual leaves are full-time teaching staff entitled to?",
  "employee_context": {
    "staff_category": "teaching",
    "employment_type": "full_time"
  },
  "top_k": 5
}
```
- **Example Output**:
```json
{
  "success": true,
  "message": "Operation completed successfully",
  "data": {
    "query_understanding": {
      "original_query": "How many casual leaves are full-time teaching staff entitled to?",
      "normalized_query": "How many casual leaves are full-time teaching staff entitled to?",
      "intent": "leave",
      "extracted_keywords": ["casual", "leaves", "full-time", "teaching", "staff", "entitled"],
      "employee_context": { "staff_category": "teaching", "employment_type": "full_time", "department": null },
      "requested_scope": { "school_id": "dps-blr-01", "is_global": false }
    },
    "chunks": [
      {
        "chunk_id": "40658a61-..._chunk_3",
        "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
        "document_name": "Leave Policy 2026",
        "version": 1,
        "content": "Full-time teaching staff are entitled to 12 days of Casual Leave (CL) per academic year...",
        "heading": "Casual Leave",
        "heading_path": ["Leave Policy", "Casual Leave"],
        "page_start": 3,
        "page_end": 3,
        "similarity_score": 0.87,
        "retrieval_mode": "hybrid",
        "dense_score": 0.87,
        "dense_rank": 1,
        "bm25_score": 11.42,
        "bm25_rank": 1,
        "rrf_score": 0.0328
      }
    ],
    "total_candidates": 20,
    "total_results": 1,
    "retrieval_status": "success",
    "retrieval_mode": "hybrid"
  }
}
```

#### `POST /api/v1/query/context`
- **What it does**: Runs Retrieval ➔ `DeterministicV1Reranker` ➔ Deduplication ➔ Token-budgeted Context Assembly (`tiktoken`), returning the formatted prompt context and `source_manifest`.
- **Example Input**:
```json
{
  "question": "How many casual leaves are full-time teaching staff entitled to?",
  "employee_context": { "staff_category": "teaching", "employment_type": "full_time" },
  "top_k": 10,
  "token_budget": 2000
}
```
- **Example Output**:
```json
{
  "success": true,
  "data": {
    "assembled_context": "[Source 1: Leave Policy 2026, page 3, Leave Policy > Casual Leave]\nFull-time teaching staff are entitled to 12 days of Casual Leave (CL) per academic year...",
    "source_manifest": [
      {
        "citation_index": 1,
        "citation_label": "[Source 1]",
        "citation_reference": "[Source 1: Leave Policy 2026, page 3, Leave Policy > Casual Leave]",
        "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
        "document_name": "Leave Policy 2026",
        "version": 1,
        "chunk_id": "40658a61-..._chunk_3",
        "page_start": 3,
        "page_end": 3
      }
    ],
    "total_tokens": 148,
    "token_budget": 2000,
    "selected_chunks_count": 1,
    "skipped_chunks_count": 0
  }
}
```

#### `POST /api/v1/query/answer`
- **What it does**: Executes the full end-to-end RAG pipeline: Retrieval ➔ Reranking ➔ Context Assembly ➔ Grounded LLM Generation (`gpt-4o`) ➔ Citation Validation.
- **Example Input**:
```json
{
  "question": "How many casual leaves are full-time teaching staff entitled to?",
  "employee_context": { "staff_category": "teaching", "employment_type": "full_time" },
  "top_k": 10,
  "token_budget": 2000
}
```
- **Example Output**:
```json
{
  "success": true,
  "data": {
    "question": "How many casual leaves are full-time teaching staff entitled to?",
    "answer": "Full-time teaching staff are entitled to 12 days of Casual Leave (CL) per academic year [Source 1].",
    "citations": [
      {
        "citation_label": "[Source 1]",
        "citation_reference": "[Source 1: Leave Policy 2026, page 3, Leave Policy > Casual Leave]",
        "document_id": "40658a61-5c54-47ba-840e-1bae8772155d",
        "document_name": "Leave Policy 2026",
        "version": 1,
        "page_start": 3,
        "page_end": 3,
        "heading": "Casual Leave"
      }
    ],
    "insufficient_evidence": false,
    "conflicting_evidence": false,
    "limitations": null,
    "context_tokens": 148,
    "model_name": "gpt-4o",
    "status": "success",
    "created_at": "2026-12-08T07:05:00Z"
  }
}
```
