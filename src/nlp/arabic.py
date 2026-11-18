# -*- coding: utf-8 -*-
"""
src/nlp/arabic.py
=================
Arabic normalization and language detection utilities for FactoryMind v2
industrial maintenance tickets (English, Egyptian Arabic, Mixed).
"""

import re
import unicodedata

# Tashkeel (diacritics) & Quranic annotations regex
TASHKEEL_REGEX = re.compile(r"[\u064B-\u0652\u0670\u0617-\u061A]")

# Tatweel (kashida)
TATWEEL_REGEX = re.compile(r"\u0640")

# Alef forms normalization: [إأآٱ] -> ا
ALEF_REGEX = re.compile(r"[\u0622\u0623\u0625\u0671]")

# Arabic-Indic digits translation table (both Eastern and Persian variants)
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"
ASCII_DIGITS = "01234567890123456789"
DIGITS_TRANSLATE_TABLE = str.maketrans(ARABIC_INDIC_DIGITS, ASCII_DIGITS)

# Common Egyptian and standard Arabic negation words to explicitly protect
ARABIC_NEGATIONS = {
    "مش", "مفيش", "لا", "لم", "لن", "ليس", "ليست", "ما", "بدون", "غير"
}
ENGLISH_NEGATIONS = {
    "not", "no", "never", "none", "neither", "nor", "without",
    "cannot", "cant", "dont", "doesnt", "didnt", "isnt", "arent",
    "wasnt", "werent", "wont", "wouldnt", "shouldnt"
}


def normalize_ar(text: str) -> str:
    """
    Normalizes Arabic text according to FactoryMind v2 requirements:
      1. Strips diacritics (tashkeel: fatha, damma, kasra, sukun, shadda, etc.).
      2. Removes tatweel (kashida).
      3. Normalizes Alef forms (إ, أ, آ, ٱ -> ا).
      4. Normalizes Yaa (ى -> ي) and Taa Marbuta (ة -> ه).
      5. Converts Arabic-Indic digits (٠-٩) to ASCII digits (0-9).
      6. Preserves negation tokens intact ('مش', 'مفيش', etc.).
      7. Normalizes excessive whitespace.

    Parameters:
        text (str): Input text string.

    Returns:
        str: Cleaned and normalized text.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # 1. Remove diacritics / tashkeel
    text = TASHKEEL_REGEX.sub("", text)

    # 2. Remove tatweel (kashida)
    text = TATWEEL_REGEX.sub("", text)

    # 3. Normalize Alef forms
    text = ALEF_REGEX.sub("ا", text)

    # 4. Normalize Alef Maqsura to Yaa and Taa Marbuta to Haa
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")

    # 5. Convert Arabic-Indic digits to ASCII 0-9
    text = text.translate(DIGITS_TRANSLATE_TABLE)

    # 6. Normalize Unicode decomposition
    text = unicodedata.normalize("NFC", text)

    # 7. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def detect_lang(text: str) -> str:
    """
    Detects language of maintenance ticket:
      - 'en': Predominantly English / Latin characters.
      - 'ar': Predominantly Arabic script.
      - 'mixed': Code-switching between Arabic and English industrial terms.

    Parameters:
        text (str): Input ticket text.

    Returns:
        str: 'en', 'ar', or 'mixed'.
    """
    if not text or not isinstance(text, str):
        return "en"

    # Count Arabic characters
    ar_chars = len(re.findall(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]", text))
    # Count Latin characters
    en_chars = len(re.findall(r"[a-zA-Z]", text))

    total_letters = ar_chars + en_chars
    if total_letters == 0:
        return "en"

    ar_ratio = ar_chars / total_letters
    en_ratio = en_chars / total_letters

    # If both languages contribute meaningfully (at least 3 characters and > 12% share)
    if ar_chars >= 3 and en_chars >= 3 and (ar_ratio >= 0.12 and en_ratio >= 0.12):
        return "mixed"

    if ar_ratio > 0.60:
        return "ar"

    if en_ratio > 0.60:
        return "en"

    if ar_chars > 0 and en_chars > 0:
        return "mixed"
    elif ar_chars > 0:
        return "ar"
    else:
        return "en"


def extract_ngrams(text: str) -> list[str]:
    """
    Combined word (1-2) grams and char (2-5) grams extractor
    for English, Egyptian Arabic, and Mixed industrial texts.
    Enables rich subword and morphological matching across scripts.
    """
    if not text:
        return []

    tokens = []
    words = text.split()

    # 1. Word 1-grams & 2-grams
    tokens.extend(words)
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]} {words[i+1]}")

    # 2. Character 2-5 grams
    clean_str = text.strip()
    str_len = len(clean_str)
    for n in range(2, 6):
        if str_len >= n:
            for i in range(str_len - n + 1):
                tokens.append(clean_str[i : i + n])

    return tokens

