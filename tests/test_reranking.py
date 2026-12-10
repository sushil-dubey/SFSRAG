"""Unit and integration tests for Phase 7 Reranking Module."""

import pytest
from app.modules.reranking.base import BaseReranker
from app.modules.reranking.reranker import DeterministicV1Reranker
from app.modules.reranking.schemas import RankedChunk
from app.modules.retrieval.schemas import RetrievedChunk


def _create_sample_chunk(
    chunk_id: str,
    content: str,
    similarity_score: float,
    heading: str = "General Provisions",
    heading_path: list = None,
    doc_name: str = "HR Manual",
    page_start: int = 1,
    page_end: int = 1,
) -> RetrievedChunk:
    """Helper to instantiate mock RetrievedChunk objects."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-test-123",
        document_name=doc_name,
        document_type="policy",
        version=1,
        content=content,
        heading=heading,
        heading_path=heading_path or [heading],
        page_start=page_start,
        page_end=page_end,
        similarity_score=similarity_score,
        school_id="sch-001",
        group_id="grp-001",
        branch_id="br-001",
    )


def test_base_reranker_cannot_be_instantiated():
    """Verify BaseReranker is an abstract base class."""
    with pytest.raises(TypeError):
        BaseReranker()


def test_reranker_empty_chunks():
    """Verify reranker handles empty chunk lists gracefully."""
    reranker = DeterministicV1Reranker()
    results = reranker.rerank(query="maternity leave policy", chunks=[])
    assert results == []


def test_reranker_weights_normalization():
    """Verify custom weights are normalized to sum to 1.0."""
    reranker = DeterministicV1Reranker(semantic_weight=2.0, lexical_weight=1.0, heading_weight=1.0)
    assert reranker.w_sem == pytest.approx(0.5)
    assert reranker.w_lex == pytest.approx(0.25)
    assert reranker.w_head == pytest.approx(0.25)


def test_reranker_heading_and_lexical_boost_reorders_candidates():
    """Verify that a candidate with matching heading and keywords is ranked higher than a pure semantic match."""
    reranker = DeterministicV1Reranker(semantic_weight=0.5, lexical_weight=0.3, heading_weight=0.2)

    # Chunk A: High semantic score from embedding, but generic content about staff general conduct
    chunk_a = _create_sample_chunk(
        chunk_id="chk-general-conduct",
        content="All employees must maintain professionalism, integrity, and arrive punctually at work premises.",
        similarity_score=0.85,
        heading="Staff Code of Conduct",
        heading_path=["General Policies", "Staff Code of Conduct"],
    )

    # Chunk B: Slightly lower semantic score, but exact heading match and rich keyword overlap for maternity leave
    chunk_b = _create_sample_chunk(
        chunk_id="chk-maternity-leave",
        content="Female teaching and non-teaching staff are eligible for 26 weeks of fully paid maternity leave.",
        similarity_score=0.75,
        heading="Maternity Leave Benefits",
        heading_path=["Leave Regulations", "Maternity Leave Benefits"],
    )

    ranked = reranker.rerank(
        query="maternity leave benefits and duration",
        chunks=[chunk_a, chunk_b],
        keywords=["maternity leave", "paid leave", "benefits"],
    )

    assert len(ranked) == 2
    # Chunk B should be boosted to rank 1 due to heading alignment and lexical density
    assert ranked[0].chunk_id == "chk-maternity-leave"
    assert ranked[0].rerank_rank == 1
    assert ranked[0].original_rank == 2
    assert ranked[0].rerank_score > ranked[1].rerank_score
    assert ranked[0].heading_score > ranked[1].heading_score
    assert ranked[0].lexical_score > ranked[1].lexical_score

    # Chunk A should now be rank 2
    assert ranked[1].chunk_id == "chk-general-conduct"
    assert ranked[1].rerank_rank == 2
    assert ranked[1].original_rank == 1


def test_reranker_scores_bounded_and_non_probabilistic():
    """Verify all scores are strictly in [0.0, 1.0] and explanation documents non-probabilistic heuristic."""
    reranker = DeterministicV1Reranker()
    chunk = _create_sample_chunk(
        chunk_id="chk-probation",
        content="Probation period shall be 6 months for all newly hired academic faculty.",
        similarity_score=0.90,
        heading="Probation Period",
    )

    results = reranker.rerank(
        query="probation period faculty",
        chunks=[chunk],
        keywords=["probation", "academic faculty"],
    )

    item = results[0]
    assert 0.0 <= item.rerank_score <= 1.0
    assert 0.0 <= item.lexical_score <= 1.0
    assert 0.0 <= item.heading_score <= 1.0
    assert 0.0 <= item.similarity_score <= 1.0

    # Ensure explanation contains the non-probability disclaimer
    assert "not confidence probability" in item.score_explanation
    assert "ranking heuristic" in item.score_explanation


def test_reranker_preserves_original_scores_and_metadata():
    """Verify original chunk fields, tenant IDs, and dates are preserved exactly."""
    reranker = DeterministicV1Reranker()
    chunk = _create_sample_chunk(
        chunk_id="chk-sample-meta",
        content="Teachers are entitled to 12 days casual leave annually.",
        similarity_score=0.72,
        heading="Casual Leave",
        doc_name="Staff Policy 2026",
        page_start=4,
        page_end=5,
    )

    ranked = reranker.rerank(query="casual leave", chunks=[chunk])
    assert len(ranked) == 1
    res = ranked[0]
    assert res.chunk_id == "chk-sample-meta"
    assert res.document_id == "doc-test-123"
    assert res.document_name == "Staff Policy 2026"
    assert res.page_start == 4
    assert res.page_end == 5
    assert res.similarity_score == 0.72
    assert res.school_id == "sch-001"
    assert res.group_id == "grp-001"
    assert res.branch_id == "br-001"


def test_reranker_hybrid_bm25_only_chunk_not_penalized():
    """Verify a top-RRF BM25-only chunk outranks a weak dense-only chunk in hybrid mode."""
    reranker = DeterministicV1Reranker(semantic_weight=0.5, lexical_weight=0.3, heading_weight=0.2)

    weak_dense = RetrievedChunk(
        chunk_id="chk-weak-dense",
        document_id="doc-1",
        document_name="HR Manual",
        document_type="policy",
        version=1,
        content="General office working hours and badge access rules.",
        heading="Office Hours",
        heading_path=["General", "Office Hours"],
        page_start=1,
        page_end=1,
        similarity_score=0.55,
        dense_score=0.55,
        dense_rank=3,
        rrf_score=0.015873,
        retrieval_mode="hybrid",
    )
    strong_bm25 = RetrievedChunk(
        chunk_id="chk-strong-bm25",
        document_id="doc-1",
        document_name="HR Manual",
        document_type="policy",
        version=1,
        content="VDU screen work requires at least 10 minutes break per 60 minutes.",
        heading="VDU Guidelines",
        heading_path=["Health", "VDU Guidelines"],
        page_start=12,
        page_end=12,
        similarity_score=0.0,
        bm25_score=5.2,
        bm25_rank=1,
        rrf_score=0.016393,
        retrieval_mode="hybrid",
    )

    ranked = reranker.rerank(
        query="VDU screen break guidelines",
        chunks=[weak_dense, strong_bm25],
        keywords=["vdu", "screen", "break"],
    )

    assert ranked[0].chunk_id == "chk-strong-bm25"
    assert ranked[0].rerank_score > ranked[1].rerank_score


def test_flashrank_reranker_reorders_and_formats_headings():
    """Verify FlashRankReranker reorders chunks using ranker scores and includes heading breadcrumbs."""
    from unittest.mock import MagicMock
    from app.modules.reranking.cross_encoder import FlashRankReranker

    captured_passages = []

    def fake_rerank(request):
        passages = request["passages"] if isinstance(request, dict) else request.passages
        captured_passages.extend(passages)
        return [
            {"id": 1, "score": 0.94},
            {"id": 0, "score": 0.21},
        ]

    mock_ranker = MagicMock()
    mock_ranker.rerank.side_effect = fake_rerank

    reranker = FlashRankReranker(model_name="ms-marco-MultiBERT-L-12", ranker=mock_ranker)
    assert reranker.rerank("leave policy", []) == []

    c1 = _create_sample_chunk(
        chunk_id="chk-1",
        content="General onboarding instructions for new employees.",
        similarity_score=0.90,
        heading="Onboarding",
        heading_path=["HR", "Onboarding"],
    )
    c2 = _create_sample_chunk(
        chunk_id="chk-2",
        content="Probationers are not eligible for earned leave during the first 6 months.",
        similarity_score=0.70,
        heading="Earned Leave",
        heading_path=["Leave Policy", "Earned Leave"],
    )

    ranked = reranker.rerank("can probationers take earned leave?", [c1, c2])

    assert len(ranked) == 2
    assert "[Leave Policy > Earned Leave]" in captured_passages[1]["text"]
    assert ranked[0].chunk_id == "chk-2"
    assert ranked[0].rerank_rank == 1
    assert ranked[0].original_rank == 2
    assert ranked[0].rerank_score == pytest.approx(0.94)
    assert "flashrank:ms-marco-MultiBERT-L-12" in (ranked[0].score_explanation or "")
    assert ranked[1].chunk_id == "chk-1"
    assert ranked[1].rerank_rank == 2


def test_bge_reranker_sigmoid_normalization_and_reordering():
    """Verify BGEReranker normalizes raw logits via sigmoid and reorders chunks."""
    from unittest.mock import MagicMock
    from app.modules.reranking.cross_encoder import BGEReranker

    mock_model = MagicMock()
    # Raw logits: chunk 0 is negative (irrelevant), chunk 1 is strongly positive (relevant)
    mock_model.predict.return_value = [-2.5, 3.2]

    reranker = BGEReranker(model_name="BAAI/bge-reranker-v2-m3", model=mock_model)
    assert reranker.rerank("notice period", []) == []

    c1 = _create_sample_chunk(
        chunk_id="chk-irrelevant",
        content="Dress code guidelines for campus events.",
        similarity_score=0.88,
        heading="Dress Code",
    )
    c2 = _create_sample_chunk(
        chunk_id="chk-notice",
        content="Confirmed staff must serve a 60-day notice period prior to resignation.",
        similarity_score=0.72,
        heading="Notice Period",
    )

    ranked = reranker.rerank("what is the notice period for confirmed staff?", [c1, c2])

    assert len(ranked) == 2
    assert ranked[0].chunk_id == "chk-notice"
    assert ranked[0].rerank_rank == 1
    assert ranked[0].original_rank == 2
    assert 0.9 < ranked[0].rerank_score <= 1.0
    assert 0.0 <= ranked[1].rerank_score < 0.2
    assert "bge:BAAI/bge-reranker-v2-m3" in (ranked[0].score_explanation or "")
    assert "raw_logit=3.2000" in (ranked[0].score_explanation or "")


def test_reranker_factory_and_settings_validation():
    """Verify create_reranker selects the configured strategy and Settings validates RERANKER_MODE."""
    from app.config import Settings
    from app.modules.reranking.cross_encoder import BGEReranker, FlashRankReranker
    from app.modules.reranking.factory import create_reranker

    s_det = Settings(RERANKER_MODE="deterministic")
    assert isinstance(create_reranker(s_det), DeterministicV1Reranker)

    s_flash = Settings(RERANKER_MODE="FLASHRANK", FLASHRANK_MODEL="ms-marco-MultiBERT-L-12")
    flash_reranker = create_reranker(s_flash)
    assert isinstance(flash_reranker, FlashRankReranker)
    assert flash_reranker.model_name == "ms-marco-MultiBERT-L-12"

    s_bge = Settings(RERANKER_MODE="bge", BGE_RERANKER_MODEL="BAAI/bge-reranker-v2-m3")
    bge_reranker = create_reranker(s_bge)
    assert isinstance(bge_reranker, BGEReranker)
    assert bge_reranker.model_name == "BAAI/bge-reranker-v2-m3"

    s_bge_large = Settings(RERANKER_MODE="bge_large")
    bge_large_reranker = create_reranker(s_bge_large)
    assert isinstance(bge_large_reranker, BGEReranker)
    assert bge_large_reranker.model_name == "BAAI/bge-reranker-large"
    assert bge_large_reranker.max_length == 512

    with pytest.raises(ValueError, match="Unsupported RERANKER_MODE"):
        Settings(RERANKER_MODE="unknown_mode")


def test_reranker_provider_singleton_and_reset():
    """Verify get_reranker_provider caches singleton and reset_reranker_provider clears it."""
    from app.api.dependencies import get_reranker_provider, reset_reranker_provider
    from app.config import Settings

    reset_reranker_provider()
    settings = Settings(RERANKER_MODE="deterministic")
    r1 = get_reranker_provider(settings)
    r2 = get_reranker_provider(settings)
    assert r1 is r2

    reset_reranker_provider()
    r3 = get_reranker_provider(settings)
    assert r3 is not r1
    reset_reranker_provider()
