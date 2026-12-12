# -*- coding: utf-8 -*-
"""
backend/nlp/normalize_ar.py
===========================
Member 3 — Section 5.2: Extraction, Arabic/Arabizi Normalization, Unit
Standardization, and Per-Sentence Language ID.

Reuses negation sets and Arabic regex/translation tables from `src/nlp/arabic.py`.
"""

import json
from pathlib import Path
import re
import unicodedata
import pypdf

from typing import Dict, List, Literal, Tuple

from src.nlp.arabic import (
    ALEF_REGEX,
    ARABIC_NEGATIONS,
    DIGITS_TRANSLATE_TABLE,
    ENGLISH_NEGATIONS,
    TASHKEEL_REGEX,
    TATWEEL_REGEX,
)

TERM_MAP_PATH = Path(__file__).resolve().parent / "terminology_map.json"
AR_RE = re.compile(r"[\u0600-\u06FF]")
EN_RE = re.compile(r"[A-Za-z]")

UNIT_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:°\s*[cC]|deg\s*[cC]|مئوية|مئويه)\b", re.I), r"\1 deg C"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:bars?|بار)\b", re.I), r"\1 bar"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:r\.?p\.?m\.?|لفة/دقيقة|لفه/دقيقه)\b", re.I), r"\1 rpm"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:n\.?m|nm|نيوتن\s*متر)\b", re.I), r"\1 Nm"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:ml|مللي|مل)\b", re.I), r"\1 ml"),
]

PROTECTED_NEGATIONS = ARABIC_NEGATIONS | ENGLISH_NEGATIONS


def normalize_text(
    text: str,
    map_arabizi: bool = True,
    standardize_units: bool = True,
) -> str:
    """
    Full bilingual normalization pipeline:
      1. Unicode NFKC
      2. Strip Arabic diacritics (tashkeel) and tatweel
      3. Unify Alef (إ,أ,آ,ٱ -> ا), Ya (ى -> ي), Ta-Marbuta (ة -> ه)
      4. Convert Arabic-Indic digits (٠-٩) to ASCII (0-9)
      5. Map Arabizi terms via terminology_map.json (protecting negations)
      6. Standardize engineering units (deg C, bar, rpm, Nm, ml)
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = TASHKEEL_REGEX.sub("", text)
    text = TATWEEL_REGEX.sub("", text)
    text = ALEF_REGEX.sub("ا", text).replace("ى", "ي").replace("ة", "ه")
    text = text.translate(DIGITS_TRANSLATE_TABLE)

    if map_arabizi and TERM_MAP_PATH.exists():
        arabizi = json.loads(TERM_MAP_PATH.read_text(encoding="utf-8")).get("arabizi_to_en", {})
        tokens = []
        for tok in text.split():
            key = tok.lower().strip(".,;:!?()[]{}")
            if key in PROTECTED_NEGATIONS:
                tokens.append(tok)
            else:
                tokens.append(arabizi.get(key, tok))
        text = " ".join(tokens)

    if standardize_units:
        for pat, repl in UNIT_PATTERNS:
            text = pat.sub(repl, text)

    return re.sub(r"\s+", " ", text).strip()


ARABIZI_WORD_RE = re.compile(r"\b(?:[a-z]*[235789][a-z]+|[a-z]+[235789][a-z]*)\b", re.I)


def _arabizi_vocab() -> set:
    if not TERM_MAP_PATH.exists():
        return set()
    try:
        return set(json.loads(TERM_MAP_PATH.read_text(encoding="utf-8")).get("arabizi_to_en", {}).keys())
    except Exception:
        return set()


def detect_language(text: str) -> Literal["en", "ar", "mixed"]:
    """Script + Arabizi heuristic per-sentence language ID ('en', 'ar', or 'mixed')."""
    raw = text or ""
    ar_n = len(AR_RE.findall(raw))
    en_n = len(EN_RE.findall(raw))
    tot = ar_n + en_n
    if tot == 0:
        return "en"
    ratio = ar_n / tot
    if ratio >= 0.75:
        return "ar"
    if ratio <= 0.15:
        toks = [t.lower().strip(".,;:!?()[]{}") for t in raw.split()]
        arabizi_hits = sum(1 for t in toks if t in _arabizi_vocab() or ARABIZI_WORD_RE.match(t))
        if arabizi_hits >= 2:
            return "mixed"
        return "en"
    return "mixed"


def extract_pdf_text(pdf_path: Path) -> List[Dict[str, str]]:
    """Extracts PDF text per page with provenance and normalized text."""

    reader = pypdf.PdfReader(str(pdf_path))
    out: List[Dict[str, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        out.append(
            {
                "page": str(idx),
                "source": pdf_path.name,
                "method": "direct_pdf" if raw.strip() else "ocr_needed",
                "raw_text": raw,
                "normalized_text": normalize_text(raw),
            }
        )
    return out
