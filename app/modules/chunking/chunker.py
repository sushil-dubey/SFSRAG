"""LlamaIndex-powered document chunking engine with Markdown heading awareness and metadata preservation."""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, TokenTextSplitter
import tiktoken

from app.modules.chunking.schemas import DocumentChunk
from app.modules.processing.schemas import DocumentProcessedResult, ProcessedPage
from app.schemas.common import current_utc_time

logger = logging.getLogger(__name__)

HEADING_REGEX = re.compile(r"^(#{1,6})\s+(.+)$")
TABLE_SEP_REGEX = re.compile(r"^\s*\|(?:\s*[:-]+[-| :]*\|)+\s*$")


class DocumentChunker:
    """Markdown-heading-aware document chunker backed by LlamaIndex node parsers."""

    def __init__(
        self,
        target_tokens: int = 500,
        max_tokens: int = 700,
        overlap_tokens: int = 50,
        encoding_name: str = "cl100k_base",
    ) -> None:
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.encoding_name = encoding_name
        self.encoder = tiktoken.get_encoding(encoding_name)

        self.markdown_parser = MarkdownNodeParser(
            include_metadata=True,
            include_prev_next_rel=False,
        )
        self.token_splitter = TokenTextSplitter(
            chunk_size=max(1, target_tokens),
            chunk_overlap=min(max(0, overlap_tokens), max(0, target_tokens - 1)),
            tokenizer=self.encoder.encode,
            include_metadata=False,
            include_prev_next_rel=False,
        )
        # Log: record LlamaIndex DocumentChunker initialization
        logger.info(
            "Initialized LlamaIndex DocumentChunker (target=%d, max=%d, overlap=%d, encoding=%s)",
            self.target_tokens,
            self.max_tokens,
            self.overlap_tokens,
            self.encoding_name,
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens using the configured tiktoken encoding."""
        if not text:
            return 0
        return len(self.encoder.encode(text))

    def _build_page_corpus(
        self,
        pages: List[ProcessedPage],
    ) -> Tuple[str, List[Tuple[int, int, int]]]:
        """Join cleaned pages into a single Markdown string and record per-page character spans."""
        parts: List[str] = []
        page_spans: List[Tuple[int, int, int]] = []
        cursor = 0

        for page in pages:
            cleaned = (page.cleaned_content or "").strip()
            if not cleaned:
                continue
            if parts:
                cursor += 2  # account for "\n\n" separator
            start = cursor
            end = start + len(cleaned)
            parts.append(cleaned)
            page_spans.append((start, end, page.page_number))
            cursor = end

        return "\n\n".join(parts), page_spans

    def _extract_heading_info(
        self,
        text: str,
        raw_header_path: str,
        seen_headings: Dict[str, str],
    ) -> Tuple[Optional[str], List[str]]:
        """Extract immediate heading and normalized heading_path (preserving # prefixes)."""
        heading: Optional[str] = None
        for line in text.splitlines():
            stripped = line.strip()
            match = HEADING_REGEX.match(stripped)
            if match:
                heading = stripped
                seen_headings[match.group(2).strip()] = stripped
                break

        parents = [
            seen_headings.get(segment.strip(), segment.strip())
            for segment in (raw_header_path or "").split("/")
            if segment.strip()
        ]
        heading_path = list(parents)
        if heading and (not heading_path or heading_path[-1] != heading):
            heading_path.append(heading)

        return heading, heading_path

    def _split_markdown_table(self, table_text: str) -> List[str]:
        """Split an oversized Markdown table by rows while repeating header and separator rows."""
        lines = [line for line in table_text.splitlines() if line.strip()]
        if len(lines) < 3 or not TABLE_SEP_REGEX.match(lines[1]):
            return self._split_with_llamaindex(table_text)

        header_block = f"{lines[0]}\n{lines[1]}"
        header_tokens = self.count_tokens(header_block)
        data_rows = lines[2:]

        chunks: List[str] = []
        current_rows: List[str] = []
        current_tokens = header_tokens

        for row in data_rows:
            row_tokens = self.count_tokens(row) + 1
            if current_rows and current_tokens + row_tokens > self.target_tokens:
                chunks.append(f"{header_block}\n" + "\n".join(current_rows))
                current_rows = [row]
                current_tokens = header_tokens + row_tokens
            else:
                current_rows.append(row)
                current_tokens += row_tokens

        if current_rows:
            chunks.append(f"{header_block}\n" + "\n".join(current_rows))

        # Log: record Markdown table split chunk count
        logger.info(
            "Split oversized Markdown table (%d data rows) into %d header-preserved chunks",
            len(data_rows),
            len(chunks),
        )
        return chunks

    def _split_with_llamaindex(self, text: str) -> List[str]:
        """Split text using LlamaIndex TokenTextSplitter without metadata overhead."""
        sub_nodes = self.token_splitter.get_nodes_from_documents([Document(text=text)])
        splits = [n.get_content().strip() for n in sub_nodes if n.get_content().strip()]
        # Log: record LlamaIndex TokenTextSplitter sub-chunk count
        logger.info(
            "LlamaIndex TokenTextSplitter split %d tokens into %d sub-chunks",
            self.count_tokens(text),
            len(splits),
        )
        return splits

    def _split_oversized_section(self, section_text: str) -> List[str]:
        """Split an oversized section, preserving Markdown table headers when present."""
        lines = section_text.splitlines()
        for idx in range(len(lines) - 1):
            if lines[idx].strip().startswith("|") and TABLE_SEP_REGEX.match(lines[idx + 1]):
                prefix = "\n".join(lines[:idx]).strip()
                table_lines: List[str] = []
                end_idx = idx
                while end_idx < len(lines) and (
                    lines[end_idx].strip().startswith("|") or not lines[end_idx].strip()
                ):
                    if lines[end_idx].strip():
                        table_lines.append(lines[end_idx])
                    end_idx += 1
                suffix = "\n".join(lines[end_idx:]).strip()

                result: List[str] = []
                if prefix:
                    result.extend(
                        [prefix]
                        if self.count_tokens(prefix) <= self.max_tokens
                        else self._split_with_llamaindex(prefix)
                    )
                table_chunks = self._split_markdown_table("\n".join(table_lines))
                if prefix and table_chunks and self.count_tokens(f"{prefix}\n\n{table_chunks[0]}") <= self.max_tokens:
                    # Keep short section heading attached to the first table chunk if it fits
                    if len(result) == 1 and result[0] == prefix:
                        result.pop()
                        table_chunks[0] = f"{prefix}\n\n{table_chunks[0]}"
                result.extend(table_chunks)
                if suffix:
                    result.extend(
                        [suffix]
                        if self.count_tokens(suffix) <= self.max_tokens
                        else self._split_with_llamaindex(suffix)
                    )
                return result

        return self._split_with_llamaindex(section_text)

    def _resolve_pages(
        self,
        chunk_text: str,
        full_text: str,
        page_spans: List[Tuple[int, int, int]],
        search_from: int,
    ) -> Tuple[List[int], int]:
        """Map a chunk's text span back to source PDF page numbers."""
        if not page_spans:
            return [1], search_from

        probe = chunk_text.strip()[:120]
        pos = full_text.find(probe, search_from) if probe else -1
        if pos == -1 and probe:
            pos = full_text.find(probe)
        if pos == -1:
            return [page_spans[0][2]], search_from

        end_pos = pos + len(chunk_text.strip())
        matched_pages = [
            page_num
            for start, end, page_num in page_spans
            if end > pos and start < end_pos
        ]
        if not matched_pages:
            matched_pages = [page_spans[0][2]]

        return sorted(set(matched_pages)), pos

    def chunk_document(
        self,
        processed_doc: DocumentProcessedResult,
        doc_metadata: Dict[str, Any],
    ) -> List[DocumentChunk]:
        """Split a processed multi-page document into DocumentChunks using LlamaIndex."""
        document_id = processed_doc.document_id
        full_text, page_spans = self._build_page_corpus(processed_doc.processed_pages)
        if not full_text.strip():
            # Log: record empty document skipped
            logger.info("No content found for document_id=%s. Returning empty chunks.", document_id)
            return []

        # Log: record assembled Markdown corpus size
        logger.info(
            "Built Markdown corpus for document_id=%s (%d non-empty pages, %d chars)",
            document_id,
            len(page_spans),
            len(full_text),
        )

        llama_doc = Document(text=full_text, metadata={"document_id": document_id})
        section_nodes = self.markdown_parser.get_nodes_from_documents([llama_doc])
        # Log: record section nodes produced by MarkdownNodeParser
        logger.info(
            "LlamaIndex MarkdownNodeParser produced %d section nodes for document_id=%s",
            len(section_nodes),
            document_id,
        )

        seen_headings: Dict[str, str] = {}
        final_nodes: List[Tuple[str, Optional[str], List[str]]] = []

        for sec_idx, section_node in enumerate(section_nodes):
            section_text = section_node.get_content().strip()
            if not section_text:
                continue

            heading, heading_path = self._extract_heading_info(
                section_text,
                section_node.metadata.get("header_path", "/"),
                seen_headings,
            )
            section_tokens = self.count_tokens(section_text)

            if section_tokens <= self.max_tokens:
                # Log: record section kept intact within max_tokens
                logger.debug(
                    "Section %d kept intact (tokens=%d <= max=%d, heading=%r)",
                    sec_idx,
                    section_tokens,
                    self.max_tokens,
                    heading,
                )
                final_nodes.append((section_text, heading, heading_path))
                continue

            # Log: record oversized section requiring splitting
            logger.info(
                "Section %d exceeds max_tokens (%d > %d, heading=%r); splitting",
                sec_idx,
                section_tokens,
                self.max_tokens,
                heading,
            )
            for sub_text in self._split_oversized_section(section_text):
                final_nodes.append((sub_text, heading, heading_path))

        emp_app = doc_metadata.get("employee_applicability") or {}
        chunks: List[DocumentChunk] = []
        search_cursor = 0

        for idx, (content, heading, heading_path) in enumerate(final_nodes):
            sorted_pages, search_cursor = self._resolve_pages(
                content,
                full_text,
                page_spans,
                search_cursor,
            )
            token_count = self.count_tokens(content)
            chunk_id = f"{document_id}_chunk_{idx}"
            # Log: record individual chunk metadata and page mapping
            logger.debug(
                "Assembled %s (tokens=%d, pages=%s, heading_path=%s)",
                chunk_id,
                token_count,
                sorted_pages,
                heading_path,
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    chunk_index=idx,
                    content=content,
                    token_count=token_count,
                    heading=heading,
                    heading_path=heading_path,
                    page_start=sorted_pages[0],
                    page_end=sorted_pages[-1],
                    source_pages=sorted_pages,
                    # Canonical school scope
                    school_id=doc_metadata.get("school_id"),
                    group_id=doc_metadata.get("group_id"),
                    branch_id=doc_metadata.get("branch_id"),
                    is_global=doc_metadata.get("is_global", False),
                    state=doc_metadata.get("state"),
                    # Employee applicability
                    staff_category=emp_app.get("staff_category"),
                    employment_type=emp_app.get("employment_type"),
                    department=emp_app.get("department"),
                    # Document details
                    document_name=doc_metadata.get("document_name", "document.pdf"),
                    document_type=doc_metadata.get("document_type", "policy"),
                    version=doc_metadata.get("version", 1),
                    effective_from=doc_metadata.get("effective_from"),
                    effective_to=doc_metadata.get("effective_to"),
                    created_at=current_utc_time(),
                )
            )

        # Log: record final chunking summary for the document
        logger.info(
            "Chunked document_id=%s with LlamaIndex into %d chunks (target=%d, max=%d, overlap=%d)",
            document_id,
            len(chunks),
            self.target_tokens,
            self.max_tokens,
            self.overlap_tokens,
        )
        return chunks
