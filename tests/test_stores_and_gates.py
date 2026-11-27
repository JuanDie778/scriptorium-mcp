"""Unit tests for Gate 4 (hard embedding guard), Gate 5 (vector anomaly), and Gate 6 (BM25)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scriptorium.core.models import Chunk, Citation
from scriptorium.evaluate.vector_anomaly import check_vector_density_anomalies
from scriptorium.index.bm25_store import (
    ACRONYM_PREFIX,
    BM25LexicalStore,
    match_acronym_boundaries,
    tokenize_for_bm25,
)
from scriptorium.index.chroma_store import ChromaVectorStore
from scriptorium.index.embedder import (
    DEFAULT_DISTANCE_METRIC,
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    DeterministicHashEmbedder,
    EmbeddingModelMismatchError,
    SentenceTransformerEmbedder,
)


def _make_chunk(chunk_id: str, doc_id: str, text: str, lang: str = "en") -> Chunk:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    citation = Citation(
        doc_id=doc_id,
        source_url=f"https://example.org/{doc_id}",
        title=doc_id,
        heading_path=["Root"],
        lang=lang,
        char_start=0,
        char_end=len(text),
        content_hash=digest,
        retrieved_at=datetime.now(UTC),
        encoding_detected="utf-8",
    )
    return Chunk(chunk_id=chunk_id, text=text, citation=citation)


def test_sentence_transformer_default_production_contract_is_lazy() -> None:
    embedder = SentenceTransformerEmbedder()
    assert embedder.model_name == DEFAULT_EMBEDDING_MODEL
    assert embedder.model_name == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert embedder.dimensions == DEFAULT_EMBEDDING_DIMENSIONS == 384
    assert embedder.distance_metric == DEFAULT_DISTANCE_METRIC == "cosine"
    assert embedder._model is None  # Must NOT load weights on init!


def test_chroma_gate4_enforces_hard_contract_and_idempotent_upsert(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_db"
    emb_a = DeterministicHashEmbedder(model_name="model-a", dimensions=64, distance_metric="cosine")

    store = ChromaVectorStore(chroma_dir, emb_a)
    chunks = [
        _make_chunk("c1", "d1", "Anton Chekhov wrote stories set in Yalta.", lang="en"),
        _make_chunk("c2", "d2", "Дмитрий Гуров гулял по набережной Ялты.", lang="ru"),
    ]
    store.upsert_chunks(chunks)
    assert store.count() == 2

    # Idempotent re-upsert: 0% duplicate vectors!
    store.upsert_chunks(chunks)
    assert store.count() == 2

    # Mismatched model name -> hard EmbeddingModelMismatchError
    emb_wrong_model = DeterministicHashEmbedder(
        model_name="model-b",
        dimensions=64,
        distance_metric="cosine",
    )
    with pytest.raises(EmbeddingModelMismatchError, match="embedding_model"):
        ChromaVectorStore(chroma_dir, emb_wrong_model)

    # Mismatched dimensions -> hard EmbeddingModelMismatchError
    emb_wrong_dims = DeterministicHashEmbedder(
        model_name="model-a",
        dimensions=128,
        distance_metric="cosine",
    )
    with pytest.raises(EmbeddingModelMismatchError, match="embedding_dimensions"):
        ChromaVectorStore(chroma_dir, emb_wrong_dims)

    # Mismatched distance metric -> hard EmbeddingModelMismatchError
    emb_wrong_metric = DeterministicHashEmbedder(
        model_name="model-a",
        dimensions=64,
        distance_metric="l2",
    )
    with pytest.raises(EmbeddingModelMismatchError, match="distance_metric"):
        ChromaVectorStore(chroma_dir, emb_wrong_metric)


def test_gate5_vector_density_anomaly_detects_collapse_and_allows_adjacent_overlap() -> None:
    emb = DeterministicHashEmbedder(dimensions=128)
    c1 = _make_chunk("c1", "doc_a", "Yalta seafront promenade and the lady with a white dog.")
    c2 = _make_chunk("c2", "doc_b", "Hospital ward overgrown with nettles and rusty chimney.")
    c3 = _make_chunk("c3", "doc_c", "Winter theatre performance in Moscow with heavy snowfall.")
    normal_vecs = emb.embed_texts([c1.text, c2.text, c3.text])

    ok_report = check_vector_density_anomalies([c1, c2, c3], normal_vecs, threshold=0.99)
    assert ok_report.passed is True
    assert ok_report.anomalous_pair_count == 0

    # Adjacent overlapping chunks inside the SAME doc should NOT be falsely flagged.
    adj_1 = _make_chunk("a1", "doc_same", "Same paragraph repeated identically.")
    adj_2 = _make_chunk("a2", "doc_same", "Same paragraph repeated identically.")
    same_vecs = emb.embed_texts([adj_1.text, adj_2.text])
    adj_report = check_vector_density_anomalies([adj_1, adj_2], same_vecs, threshold=0.99)
    assert adj_report.passed is True

    # Non-adjacent collapsed vectors (e.g. silent mojibake or boilerplate collapse across docs).
    bad_1 = _make_chunk("b1", "doc_x", "Boilerplate error page 404 corrupted archive.")
    bad_2 = _make_chunk("b2", "doc_y", "Boilerplate error page 404 corrupted archive.")
    bad_vecs = emb.embed_texts([bad_1.text, bad_2.text])
    bad_report = check_vector_density_anomalies([bad_1, bad_2], bad_vecs, threshold=0.99)
    assert bad_report.passed is False
    assert bad_report.anomalous_pair_count == 1
    assert set(bad_report.anomalous_chunk_ids) == {"b1", "b2"}
    assert bad_report.sample_pairs[0].cosine_similarity > 0.99


def test_gate6_bm25_stopwords_and_unicode_word_boundary_acronyms(tmp_path: Path) -> None:
    en_tokens = tokenize_for_bm25("The lady with the dog in the garden", lang="en")
    assert "the" not in en_tokens
    assert "with" not in en_tokens
    assert "in" not in en_tokens
    assert "lady" in en_tokens and "dog" in en_tokens

    ru_tokens = tokenize_for_bm25("И в саду на набережной гуляла дама с собачкой", lang="ru")
    assert "и" not in ru_tokens
    assert "в" not in ru_tokens
    assert "на" not in ru_tokens
    assert "с" not in ru_tokens
    assert "набережной" in ru_tokens and "дама" in ru_tokens

    # Case-aware acronym preservation: 'IT' and 'MCP' preserved while lowercase 'it' is stripped.
    acr_tokens = tokenize_for_bm25("It uses the MCP protocol for IT and ЭВМ archives.", lang="en")
    assert "it" not in acr_tokens
    assert f"{ACRONYM_PREFIX}MCP" in acr_tokens
    assert f"{ACRONYM_PREFIX}IT" in acr_tokens
    assert f"{ACRONYM_PREFIX}ЭВМ" in acr_tokens

    # Strict Unicode word-boundary acronym matching
    spans = match_acronym_boundaries("Use IT systems, wait for it, MIT is distinct.", "IT")
    assert len(spans) == 1
    assert "Use IT systems, wait for it, MIT is distinct."[spans[0][0] : spans[0][1]] == "IT"

    # End-to-end BM25 store query verifying acronym precision & language filter.
    store = BM25LexicalStore(tmp_path / "bm25")
    chunks = [
        _make_chunk(
            "ch_mcp",
            "d1",
            "The MCP specification defines read-only evidence tools.",
            "en",
        ),
        _make_chunk("ch_noise", "d2", "In the town it was raining and waiting quietly.", "en"),
        _make_chunk("ch_ru", "d3", "Архив советских ЭВМ и документации по кодировке.", "ru"),
    ]
    store.build_and_save(chunks)

    reloaded = BM25LexicalStore(tmp_path / "bm25")
    reloaded.load()
    assert reloaded.count() == 3

    mcp_hits = reloaded.query("MCP tools", k=3, lang="en")
    assert len(mcp_hits) == 1
    assert mcp_hits[0].chunk_id == "ch_mcp"

    ru_hits = reloaded.query("ЭВМ кодировке", k=3, lang="ru")
    assert len(ru_hits) == 1
    assert ru_hits[0].chunk_id == "ch_ru"

    # Lowercase 'it' must NOT falsely match 'MCP' or 'IT' uppercase acronyms or noise stopword.
    it_upper_hits = reloaded.query("IT", k=3, lang="en")
    assert it_upper_hits == []
