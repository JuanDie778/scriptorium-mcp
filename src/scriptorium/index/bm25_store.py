"""Language-aware BM25 lexical store with Unicode word-boundary acronym handling (Gate 6)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import bm25s

from scriptorium.core.models import Chunk, SearchResult
from scriptorium.ingest.html_to_md import detect_language

# Curated multilingual function-word stopword sets (Gate 6).
STOPWORDS_BY_LANG: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "been",
            "being",
            "but",
            "by",
            "can",
            "did",
            "do",
            "does",
            "for",
            "from",
            "had",
            "has",
            "have",
            "he",
            "her",
            "hers",
            "him",
            "his",
            "if",
            "in",
            "into",
            "is",
            "it",
            "its",
            "no",
            "not",
            "of",
            "on",
            "or",
            "our",
            "she",
            "so",
            "such",
            "than",
            "that",
            "the",
            "their",
            "them",
            "then",
            "there",
            "these",
            "they",
            "this",
            "to",
            "up",
            "us",
            "was",
            "we",
            "were",
            "what",
            "when",
            "where",
            "which",
            "who",
            "will",
            "with",
            "would",
            "you",
            "your",
        }
    ),
    "ru": frozenset(
        {
            "а",
            "без",
            "более",
            "бы",
            "был",
            "была",
            "были",
            "было",
            "быть",
            "в",
            "вам",
            "вас",
            "ведь",
            "во",
            "вот",
            "впрочем",
            "все",
            "всего",
            "всех",
            "всю",
            "вы",
            "где",
            "да",
            "даже",
            "для",
            "до",
            "его",
            "ее",
            "её",
            "ей",
            "ему",
            "если",
            "есть",
            "еще",
            "ещё",
            "ж",
            "же",
            "за",
            "здесь",
            "и",
            "из",
            "или",
            "им",
            "их",
            "к",
            "как",
            "какая",
            "какой",
            "когда",
            "кто",
            "ли",
            "меня",
            "мне",
            "может",
            "мой",
            "мы",
            "на",
            "над",
            "надо",
            "нас",
            "не",
            "него",
            "нее",
            "неё",
            "ней",
            "нет",
            "ни",
            "ним",
            "них",
            "но",
            "ну",
            "о",
            "об",
            "один",
            "он",
            "она",
            "они",
            "от",
            "по",
            "под",
            "после",
            "потом",
            "потому",
            "почти",
            "при",
            "про",
            "раз",
            "с",
            "сам",
            "себе",
            "себя",
            "сейчас",
            "со",
            "так",
            "такой",
            "там",
            "тебя",
            "тем",
            "теперь",
            "то",
            "того",
            "тоже",
            "только",
            "том",
            "тот",
            "тут",
            "ты",
            "у",
            "уж",
            "уже",
            "хоть",
            "чего",
            "чем",
            "через",
            "что",
            "чтоб",
            "чтобы",
            "эти",
            "этого",
            "этой",
            "этом",
            "этот",
            "эту",
            "я",
        }
    ),
    "es": frozenset(
        {
            "a",
            "al",
            "como",
            "con",
            "de",
            "del",
            "el",
            "en",
            "entre",
            "es",
            "esta",
            "este",
            "fue",
            "han",
            "hay",
            "la",
            "las",
            "lo",
            "los",
            "mas",
            "más",
            "no",
            "o",
            "para",
            "pero",
            "por",
            "que",
            "se",
            "ser",
            "sin",
            "sobre",
            "son",
            "su",
            "sus",
            "todo",
            "un",
            "una",
            "unas",
            "unos",
            "y",
            "ya",
        }
    ),
    "fr": frozenset(
        {
            "au",
            "aux",
            "avec",
            "ce",
            "ces",
            "dans",
            "de",
            "des",
            "du",
            "elle",
            "en",
            "est",
            "et",
            "il",
            "ils",
            "la",
            "le",
            "les",
            "leur",
            "mais",
            "ne",
            "ou",
            "par",
            "pas",
            "plus",
            "pour",
            "que",
            "qui",
            "se",
            "son",
            "sur",
            "un",
            "une",
        }
    ),
    "de": frozenset(
        {
            "aber",
            "als",
            "am",
            "an",
            "auch",
            "auf",
            "aus",
            "bei",
            "bin",
            "bis",
            "da",
            "das",
            "dem",
            "den",
            "der",
            "des",
            "die",
            "ein",
            "eine",
            "einem",
            "einen",
            "einer",
            "er",
            "es",
            "für",
            "hat",
            "im",
            "in",
            "ist",
            "mit",
            "nach",
            "nicht",
            "oder",
            "sie",
            "sind",
            "und",
            "von",
            "vor",
            "war",
            "wie",
            "wir",
            "zu",
            "zum",
            "zur",
        }
    ),
}

_UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ALPHA_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_ACRONYM_RE = re.compile(r"^[A-ZА-ЯЁ][A-ZА-ЯЁ0-9]{1,5}$")
_CYRILLIC_LANGS: frozenset[str] = frozenset({"ru", "uk", "bg", "mk", "sr", "be"})
_LATIN_LANGS: frozenset[str] = frozenset({"en", "es", "fr", "de", "it", "pt", "nl", "pl"})
ACRONYM_PREFIX = "__acr__"


def is_short_acronym(token: str) -> bool:
    """Return True for short uppercase Latin/Cyrillic technical acronyms (len 2..6)."""
    return bool(_ACRONYM_RE.match(token)) and any(ch.isalpha() for ch in token)


def match_acronym_boundaries(text: str, acronym: str) -> list[tuple[int, int]]:
    """Find case-sensitive Unicode word-boundary spans for a short technical acronym."""
    if not acronym:
        return []
    pattern = re.compile(rf"(?<![^\W_]){re.escape(acronym)}(?![^\W_])", re.UNICODE)
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def _detect_query_language(query_text: str, filter_lang: str | None = None) -> str:
    """Detect query language for stopword stripping without conflating cross-lingual doc filters."""
    alpha_chars = "".join(_ALPHA_RE.findall(query_text))
    if len(alpha_chars) >= 20:
        return detect_language(query_text)

    if filter_lang:
        fl = filter_lang.lower()
        cyr = sum(1 for ch in alpha_chars if "\u0400" <= ch <= "\u04ff")
        lat = sum(1 for ch in alpha_chars if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
        if cyr > lat and fl in _CYRILLIC_LANGS:
            return fl
        if lat >= cyr and lat > 0 and fl in _LATIN_LANGS:
            return fl

    return detect_language(query_text)


def tokenize_for_bm25(
    text: str,
    *,
    lang: str | None = None,
    is_query: bool = False,
) -> list[str]:
    """Tokenize text with language-aware stopword stripping and case-aware acronym tokens."""
    raw_tokens = _UNICODE_WORD_RE.findall(text)
    if not raw_tokens:
        return []

    resolved_lang = lang
    if not resolved_lang or resolved_lang == "auto":
        resolved_lang = detect_language(text)

    stopwords = STOPWORDS_BY_LANG.get(resolved_lang.lower(), frozenset())

    emitted: list[str] = []
    for tok in raw_tokens:
        lowered = tok.lower()
        if is_short_acronym(tok):
            # Case-aware acronym token: prevents 'IT'/'US'/'MCP' colliding with stopwords or words.
            emitted.append(f"{ACRONYM_PREFIX}{tok}")
            # At index time, also emit lowercase non-stopword form so uppercase headings
            # (e.g. '# YALTA', 'DOG') remain retrievable by lowercase queries while
            # uppercase acronym queries ('IT', 'MCP') stay strictly case-sensitive.
            if not is_query and lowered not in stopwords:
                emitted.append(lowered)
            continue

        if lowered in stopwords:
            continue
        emitted.append(lowered)

    if not emitted:
        # Safe fallback if input consists exclusively of stopwords.
        return [tok.lower() for tok in raw_tokens]
    return emitted


class BM25LexicalStore:
    """Persistent bm25s lexical index paired with exact chunk metadata storage."""

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.chunks_path = self.persist_dir / "chunks.jsonl"
        self._retriever: bm25s.BM25 | None = None
        self._chunks: list[Chunk] = []
        self._chunk_by_id: dict[str, Chunk] = {}

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def count(self) -> int:
        return len(self._chunks)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunk_by_id.get(chunk_id)

    def build_and_save(self, chunks: Sequence[Chunk]) -> None:
        """Tokenize chunks with language-aware stopwords, build bm25s index, and persist."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._chunks = list(chunks)
        self._chunk_by_id = {ch.chunk_id: ch for ch in self._chunks}

        with self.chunks_path.open("w", encoding="utf-8", newline="\n") as fh:
            for ch in self._chunks:
                fh.write(ch.model_dump_json() + "\n")

        if not self._chunks:
            self._retriever = None
            return

        tokenized_corpus = [
            tokenize_for_bm25(ch.text, lang=ch.citation.lang) for ch in self._chunks
        ]
        retriever = bm25s.BM25()
        retriever.index(tokenized_corpus, show_progress=False)
        retriever.save(str(self.persist_dir))
        self._retriever = retriever

    def load(self) -> None:
        """Load persisted bm25s index and aligned chunks.jsonl from disk."""
        self._chunks = []
        self._chunk_by_id = {}
        if self.chunks_path.exists():
            for line in self.chunks_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    ch = Chunk.model_validate_json(line)
                    self._chunks.append(ch)
                    self._chunk_by_id[ch.chunk_id] = ch

        if not self._chunks:
            self._retriever = None
            return

        self._retriever = bm25s.BM25.load(str(self.persist_dir), load_corpus=False)

    def query(
        self,
        query_text: str,
        *,
        k: int = 8,
        lang: str | None = None,
    ) -> list[SearchResult]:
        """Run stopword-aware lexical BM25 retrieval with optional language filtering."""
        if self._retriever is None or not self._chunks or k <= 0 or not query_text.strip():
            return []

        query_lang = _detect_query_language(query_text, filter_lang=lang)
        query_tokens = tokenize_for_bm25(query_text, lang=query_lang, is_query=True)
        if not query_tokens:
            return []

        # Retrieve extra candidates when filtering by language so top-k can be filled cleanly.
        fetch_k = len(self._chunks) if lang else min(k, len(self._chunks))
        indices, scores = self._retriever.retrieve(
            [query_tokens],
            k=fetch_k,
            show_progress=False,
        )

        results: list[SearchResult] = []
        for idx, raw_score in zip(indices[0].tolist(), scores[0].tolist(), strict=True):
            score = float(raw_score)
            if score <= 0.0:
                continue
            chunk = self._chunks[int(idx)]
            if lang and chunk.citation.lang.lower() != lang.lower():
                continue
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=round(score, 6),
                    citation=chunk.citation,
                )
            )
            if len(results) >= k:
                break

        return results
