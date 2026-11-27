"""Strict multi-encoding normalization and double-mojibake defense (Gate 1)."""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass

import chardet
import charset_normalizer
from pydantic import BaseModel, Field

# Byte-reinterpretation signatures of UTF-8 U+FFFD (0xEF 0xBF 0xBD) under single-byte codepages.
DOUBLE_MOJIBAKE_SIGNATURES: tuple[str, ...] = (
    "\u043f\u0457\u0405",  # cp1251: 'пїЅ'
    "\u00ef\u00bf\u00bd",  # latin-1 / cp1252: 'ï¿½'
    "\u041e\u00a9\u256b",  # koi8-r exact: 'О©╫'
    "\u043e\u00a9\u256b",  # koi8-r lowercase variant: 'о©╫'
    "\u044f\u2510\u255c",  # cp866: 'я┐╜'
    "\u044f\u041f\u041d",  # iso-8859-5: 'яПН'
    "\u043f\u045a\u0459",  # mac_cyrillic: 'пњљ'
)

# High-frequency Russian lowercase bigrams used for Cyrillic script coherence scoring.
_RUSSIAN_COMMON_BIGRAMS: frozenset[str] = frozenset(
    {
        "ст",
        "но",
        "то",
        "на",
        "ен",
        "ов",
        "ни",
        "ра",
        "во",
        "ко",
        "ос",
        "ер",
        "ро",
        "ре",
        "го",
        "ор",
        "та",
        "пр",
        "те",
        "не",
        "по",
        "ал",
        "ол",
        "ла",
        "ка",
        "ел",
        "ан",
        "ло",
        "ин",
        "от",
        "ли",
        "де",
        "за",
        "со",
        "ва",
        "да",
        "ме",
        "ве",
        "ес",
        "ит",
        "ле",
        "ри",
        "ми",
        "че",
        "ти",
        "бы",
        "мо",
        "вс",
        "ск",
        "тр",
        "ть",
        "ся",
        "ый",
        "ое",
        "ие",
        "ий",
        "ом",
        "ем",
        "ам",
        "им",
        "од",
        "ед",
        "ак",
        "ил",
        "ей",
        "ой",
        "ки",
        "об",
        "ис",
        "ут",
        "ав",
        "же",
        "до",
        "из",
        "ны",
        "ат",
        "ет",
        "ят",
        "ян",
    }
)

_RUSSIAN_LOWER = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
_RUSSIAN_UPPER = frozenset("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
_EXTENDED_CYRILLIC_OK = frozenset("іїєґІЇЄҐ")

_META_CHARSET_RE = re.compile(
    rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)
_XML_ENCODING_RE = re.compile(
    rb"""<\?xml[^>]+encoding\s*=\s*["']([A-Za-z0-9._-]+)["']""",
    re.IGNORECASE,
)
_HTTP_CHARSET_RE = re.compile(r"charset\s*=\s*['\"]?([A-Za-z0-9._-]+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LATIN_ACCENT_RUN_RE = re.compile(r"[\u00c0-\u00ff]{3,}")
_BOX_BURST_RE = re.compile(r"[\u2500-\u259f]{3,}")

LEGACY_CYRILLIC_CODECS: tuple[str, ...] = ("cp1251", "koi8-r", "cp866", "iso-8859-5")
LEGACY_LATIN_CODECS: tuple[str, ...] = ("cp1252", "iso-8859-1")


class EncodingDecodeError(ValueError):
    """Raised when strict decoding fails or corruption exceeds quarantine thresholds."""


class DecodeResult(BaseModel):
    """Result of strict byte decoding and mojibake auditing."""

    text: str
    encoding_detected: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    double_mojibake_hits: int = Field(default=0, ge=0)
    replacement_char_count: int = Field(default=0, ge=0)
    is_quarantined: bool = False


def canonicalize_codec(name: str | None) -> str | None:
    """Resolve an encoding alias to Python's canonical codec name, or None if invalid."""
    if not name:
        return None
    cleaned = name.strip().strip("\"'").lower()
    if not cleaned or cleaned == "auto":
        return None
    aliases = {
        "win-1251": "cp1251",
        "windows-1251": "cp1251",
        "cp-1251": "cp1251",
        "koi8r": "koi8-r",
        "utf8": "utf-8",
        "latin1": "iso8859-1",
    }
    cleaned = aliases.get(cleaned, cleaned)
    try:
        return codecs.lookup(cleaned).name
    except LookupError:
        return None


def detect_double_mojibake(text: str) -> int:
    """Count known single-byte reinterpretations of UTF-8 U+FFFD (EF BF BD)."""
    if not text:
        return 0
    hits = sum(text.count(sig) for sig in DOUBLE_MOJIBAKE_SIGNATURES)
    # Catch repeated shade block bursts (U+2591) produced by broken codepage chains.
    hits += len(re.findall(r"\u2591{3,}", text))
    return hits


def extract_declared_charset(raw_bytes: bytes, http_content_type: str | None = None) -> list[str]:
    """Extract declared charsets from HTTP headers, XML prologs, and HTML <meta> tags."""
    declared: list[str] = []
    if http_content_type:
        m = _HTTP_CHARSET_RE.search(http_content_type)
        if m:
            codec = canonicalize_codec(m.group(1))
            if codec and codec not in declared:
                declared.append(codec)

    head = raw_bytes[:4096]
    for pattern in (_XML_ENCODING_RE, _META_CHARSET_RE):
        for match in pattern.finditer(head):
            try:
                raw_name = match.group(1).decode("ascii", errors="strict")
            except UnicodeDecodeError:
                continue
            codec = canonicalize_codec(raw_name)
            if codec and codec not in declared:
                declared.append(codec)
    return declared


@dataclass(slots=True)
class _ScoredCandidate:
    codec: str
    text: str
    score: float
    confidence: float
    double_mojibake_hits: int
    replacement_char_count: int


def _visible_text_sample(text: str, max_chars: int = 20000) -> str:
    sample = text[:max_chars]
    if "<" in sample and ">" in sample:
        sample = _HTML_TAG_RE.sub(" ", sample)
    return sample


def _score_candidate(
    text: str,
    codec: str,
    *,
    is_utf8_multibyte: bool,
    is_hint: bool,
    is_declared: bool,
    cn_rank_bonus: float,
    chardet_bonus: float,
) -> _ScoredCandidate:
    double_hits = detect_double_mojibake(text)
    repl_count = text.count("\ufffd")
    sample = _visible_text_sample(text)

    score = 0.0
    if is_utf8_multibyte and codec == "utf-8":
        score += 5.0
    if is_hint:
        score += 1.5
    if is_declared:
        score += 0.25
    score += cn_rank_bonus + chardet_bonus

    # Severe penalties for corruption markers.
    score -= double_hits * 8.0
    score -= repl_count * 8.0

    # Control chars (excluding tab, LF, CR) & box drawing glyphs inside text.
    bad_ctrl = sum(
        1 for ch in sample if (ord(ch) < 32 and ch not in "\t\n\r") or 0x7F <= ord(ch) <= 0x9F
    )
    box_chars = sum(1 for ch in sample if 0x2500 <= ord(ch) <= 0x259F)
    non_ascii = [ch for ch in sample if ord(ch) >= 128]
    non_ascii_count = len(non_ascii)

    if non_ascii_count > 0:
        score -= (bad_ctrl / max(len(sample), 1)) * 20.0
        score -= (box_chars / non_ascii_count) * 12.0
        if _BOX_BURST_RE.search(sample):
            score -= 2.5

    # Cyrillic script coherence scoring (distinguishes cp1251 vs koi8-r vs cp866 vs iso-8859-5).
    cyrillic_chars = [ch for ch in non_ascii if "\u0400" <= ch <= "\u04ff"]
    cyr_count = len(cyrillic_chars)
    if cyr_count >= 4:
        lower_ru = sum(1 for ch in cyrillic_chars if ch in _RUSSIAN_LOWER)
        upper_ru = sum(1 for ch in cyrillic_chars if ch in _RUSSIAN_UPPER)
        ext_cyr = sum(
            1
            for ch in cyrillic_chars
            if ch not in _RUSSIAN_LOWER
            and ch not in _RUSSIAN_UPPER
            and ch not in _EXTENDED_CYRILLIC_OK
        )
        std_cyr = lower_ru + upper_ru

        # Natural prose is predominantly lowercase (including title-cased words like 'Ялта');
        # cp1251<->koi8-r swaps case ranges! Cap lower bonus at 0.70 so mac-cyrillic doesn't
        # beat cp1251 by turning an initial capital 'Я' (0xDF) into lowercase 'я'.
        lower_ratio = lower_ru / cyr_count
        upper_ratio = upper_ru / cyr_count
        ext_ratio = ext_cyr / cyr_count

        score += min(lower_ratio, 0.70) * 3.0
        if upper_ratio > 0.55:
            score -= (upper_ratio - 0.55) * 10.0
        score -= ext_ratio * 8.0
        if codec in ("cp1251", "koi8-r", "cp866", "iso8859-5"):
            score += 0.35

        # Mid-word case inversions (e.g. lower->UPPER inside Cyrillic words).
        inversions = 0
        total_pairs = 0
        bigram_hits = 0
        for idx in range(len(sample) - 1):
            a, b = sample[idx], sample[idx + 1]
            if "\u0400" <= a <= "\u04ff" and "\u0400" <= b <= "\u04ff":
                total_pairs += 1
                if a in _RUSSIAN_LOWER and b in _RUSSIAN_UPPER:
                    inversions += 1
                pair = (a + b).lower()
                if pair in _RUSSIAN_COMMON_BIGRAMS:
                    bigram_hits += 1

        if total_pairs > 0:
            bigram_rate = bigram_hits / total_pairs
            inversion_rate = inversions / total_pairs
            score += bigram_rate * 8.0
            score -= inversion_rate * 12.0

        # Penalize Cyrillic decoded from UTF-8 bytes as cp1251 (lots of 'Р'/'С' prefixes).
        if std_cyr > 0:
            rs_prefix_ratio = sum(1 for ch in cyrillic_chars if ch in ("Р", "С")) / cyr_count
            if rs_prefix_ratio > 0.35:
                score -= (rs_prefix_ratio - 0.35) * 12.0

    # Penalize Latin-1/CP1252 mojibake of Cyrillic or UTF-8 (long runs of accented chars).
    accent_runs = _LATIN_ACCENT_RUN_RE.findall(sample)
    if accent_runs:
        accent_run_chars = sum(len(run) for run in accent_runs)
        score -= (accent_run_chars / max(non_ascii_count, 1)) * 10.0

    # Map unbounded score to a bounded [0.0, 1.0] confidence estimate.
    if double_hits > 0 or repl_count > 0:
        confidence = max(0.0, min(0.4, 0.35 - 0.05 * (double_hits + repl_count)))
    elif is_utf8_multibyte and codec == "utf-8":
        confidence = 0.99
    else:
        confidence = max(0.05, min(0.99, 0.5 + score * 0.08))

    return _ScoredCandidate(
        codec=codec,
        text=text,
        score=score,
        confidence=round(confidence, 4),
        double_mojibake_hits=double_hits,
        replacement_char_count=repl_count,
    )


class EncodingNormalizer:
    """Strict encoding normalizer that bans silent replacement and flags double-mojibake."""

    def __init__(
        self,
        *,
        max_double_mojibake_hits: int = 3,
        max_replacement_ratio: float = 0.01,
        max_replacement_chars: int = 3,
    ) -> None:
        self.max_double_mojibake_hits = max_double_mojibake_hits
        self.max_replacement_ratio = max_replacement_ratio
        self.max_replacement_chars = max_replacement_chars

    def _is_corrupted(self, text: str, double_hits: int, repl_count: int) -> bool:
        length = max(len(text), 1)
        if double_hits >= self.max_double_mojibake_hits:
            return True
        if double_hits > 0 and (double_hits * 3) / length > self.max_replacement_ratio:
            return True
        if repl_count >= self.max_replacement_chars:
            return True
        if repl_count > 0 and (repl_count / length) > self.max_replacement_ratio:
            return True
        return False

    def _finalize(
        self,
        text: str,
        codec: str,
        confidence: float,
        *,
        allow_quarantine: bool,
        raw_fffd_byte_hits: int = 0,
    ) -> DecodeResult:
        double_hits = detect_double_mojibake(text)
        if codec != "utf-8" and raw_fffd_byte_hits > 0:
            # Prevent unmonitored single-byte codepages (e.g. cp874/cp1250) from evading
            # Gate 1 quarantine when raw UTF-8 U+FFFD byte triplets (EF BF BD) are present.
            double_hits = max(double_hits, raw_fffd_byte_hits)
        repl_count = text.count("\ufffd")
        quarantined = self._is_corrupted(text, double_hits, repl_count)

        effective_confidence = confidence
        if double_hits > 0 or repl_count > 0:
            effective_confidence = round(
                min(confidence, max(0.0, 0.35 - 0.05 * (double_hits + repl_count))),
                4,
            )

        if quarantined and not allow_quarantine:
            raise EncodingDecodeError(
                f"Detected silent encoding corruption (codec={codec}, "
                f"double_mojibake_hits={double_hits}, replacement_chars={repl_count})."
            )
        return DecodeResult(
            text=text,
            encoding_detected=codec,
            confidence=effective_confidence,
            double_mojibake_hits=double_hits,
            replacement_char_count=repl_count,
            is_quarantined=quarantined,
        )

    def _decode_bom(self, raw_bytes: bytes) -> tuple[str, str] | None:
        if raw_bytes.startswith(codecs.BOM_UTF8):
            return raw_bytes.decode("utf-8-sig", errors="strict"), "utf-8"
        if raw_bytes.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            return raw_bytes.decode("utf-32", errors="strict"), "utf-32"
        if raw_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return raw_bytes.decode("utf-16", errors="strict"), "utf-16"
        return None

    def decode_bytes(
        self,
        raw_bytes: bytes,
        *,
        encoding_hint: str = "auto",
        http_content_type: str | None = None,
        allow_quarantine: bool = False,
    ) -> DecodeResult:
        """Strictly decode bytes into UTF-8 str without silent errors='replace' fallback."""
        if not raw_bytes:
            return DecodeResult(
                text="",
                encoding_detected="utf-8",
                confidence=1.0,
                double_mojibake_hits=0,
                replacement_char_count=0,
                is_quarantined=False,
            )

        raw_fffd_byte_hits = raw_bytes.count(b"\xef\xbf\xbd")

        # 1. Explicit Unicode BOMs take precedence.
        try:
            bom_decoded = self._decode_bom(raw_bytes)
        except UnicodeDecodeError as exc:
            if allow_quarantine:
                return DecodeResult(
                    text="",
                    encoding_detected="invalid-bom",
                    confidence=0.0,
                    double_mojibake_hits=raw_fffd_byte_hits,
                    replacement_char_count=0,
                    is_quarantined=True,
                )
            raise EncodingDecodeError(f"Invalid Unicode BOM payload: {exc}") from exc
        if bom_decoded is not None:
            text, codec = bom_decoded
            return self._finalize(
                text,
                codec,
                1.0,
                allow_quarantine=allow_quarantine,
                raw_fffd_byte_hits=raw_fffd_byte_hits,
            )

        # 2. Pure ASCII fast-path.
        has_high_bit = any(byte >= 0x80 for byte in raw_bytes)
        if not has_high_bit:
            text = raw_bytes.decode("ascii", errors="strict")
            return self._finalize(text, "utf-8", 1.0, allow_quarantine=allow_quarantine)

        # 3. Strict UTF-8 short-circuit: valid multi-byte UTF-8 sequences virtually never
        # occur by accident in legacy single-byte archives. Checking UTF-8 first also ensures
        # corrupted UTF-8 payloads (raw U+FFFD or UTF-8-encoded double-mojibake) cannot be
        # masked by falling back to a single-byte codepage.
        hint_codec = canonicalize_codec(encoding_hint)
        try:
            utf8_text: str | None = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            utf8_text = None

        if utf8_text is not None:
            utf8_double = detect_double_mojibake(utf8_text)
            utf8_repl = utf8_text.count("\ufffd")
            if self._is_corrupted(utf8_text, utf8_double, utf8_repl) or hint_codec in (
                None,
                "utf-8",
            ):
                return self._finalize(
                    utf8_text,
                    "utf-8",
                    0.99,
                    allow_quarantine=allow_quarantine,
                )

        # 4. Collect candidate codecs in priority order.
        declared_codecs = extract_declared_charset(raw_bytes, http_content_type=http_content_type)

        candidates: list[str] = []

        def _add(codec_name: str | None) -> None:
            canon = canonicalize_codec(codec_name)
            if canon and canon not in candidates:
                candidates.append(canon)

        _add(hint_codec)
        _add("utf-8")
        for c in declared_codecs:
            _add(c)

        # Gather statistical hints from charset-normalizer and chardet.
        cn_bonuses: dict[str, float] = {}
        try:
            cn_matches = charset_normalizer.from_bytes(raw_bytes)
            for idx, match in enumerate(cn_matches):
                canon = canonicalize_codec(match.encoding)
                if canon:
                    _add(canon)
                    # Top match gets stronger bonus, damped by chaos.
                    bonus = max(0.0, (1.5 - idx * 0.4) * (1.0 - float(match.chaos)))
                    cn_bonuses[canon] = max(cn_bonuses.get(canon, 0.0), bonus)
        except Exception:
            pass

        chardet_bonuses: dict[str, float] = {}
        try:
            detected = chardet.detect(raw_bytes)
            det_enc = canonicalize_codec(detected.get("encoding"))
            det_conf = float(detected.get("confidence") or 0.0)
            if det_enc:
                _add(det_enc)
                chardet_bonuses[det_enc] = det_conf * 1.2
        except Exception:
            pass

        for c in LEGACY_CYRILLIC_CODECS:
            _add(c)
        for c in LEGACY_LATIN_CODECS:
            _add(c)

        # 5. Strictly decode every candidate and rank by script coherence & corruption checks.
        preferred_order = (
            "utf-8",
            "cp1251",
            "koi8-r",
            "cp866",
            "iso8859-5",
            "cp1252",
            "iso8859-1",
        )
        scored: list[_ScoredCandidate] = []
        for codec in candidates:
            try:
                decoded = raw_bytes.decode(codec, errors="strict")
            except (UnicodeDecodeError, LookupError):
                continue

            scored.append(
                _score_candidate(
                    decoded,
                    codec,
                    is_utf8_multibyte=(codec == "utf-8" and has_high_bit),
                    is_hint=(hint_codec is not None and codec == hint_codec),
                    is_declared=(codec in declared_codecs),
                    cn_rank_bonus=cn_bonuses.get(codec, 0.0),
                    chardet_bonus=chardet_bonuses.get(codec, 0.0),
                )
            )

        if not scored:
            raise EncodingDecodeError(
                "No candidate codec could strictly decode the payload without errors."
            )

        best = max(scored, key=lambda item: item.score)
        # If multiple codecs decode to the exact same text, prefer canonical standard codec names
        # (e.g. cp866 over cp1125 when Russian DOS bytes match identically).
        same_text = [c for c in scored if c.text == best.text]
        if len(same_text) > 1:
            for pref in preferred_order:
                for cand in same_text:
                    if cand.codec == pref:
                        best = cand
                        break
                else:
                    continue
                break

        return self._finalize(
            best.text,
            best.codec,
            best.confidence,
            allow_quarantine=allow_quarantine,
            raw_fffd_byte_hits=raw_fffd_byte_hits,
        )
