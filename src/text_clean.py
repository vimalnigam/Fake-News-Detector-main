#!/usr/bin/env python3
"""
Utility functions for text normalization used by the fake-news detector.

Default behavior:
- Lowercase
- Remove URLs, emails, HTML tags
- Strip non-ASCII characters
- Remove stopwords (English)
- Apply stemming (Porter)
- Collapse multiple whitespace into a single space
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

# Precompiled patterns (module-level so they compile once)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
NUMBERS_RE = re.compile(r"\d+")
PUNCTUATION_RE = re.compile(r"[^\w\s]")
EXTRA_SPACE_RE = re.compile(r"\s+")

# ---------- Lazy-loaded NLTK resources ----------
_stopwords: set | None = None
_stemmer = None


def _get_stopwords() -> set:
    global _stopwords
    if _stopwords is None:
        import nltk
        try:
            from nltk.corpus import stopwords as sw
            _stopwords = set(sw.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords as sw
            _stopwords = set(sw.words("english"))
    return _stopwords


def _get_stemmer():
    global _stemmer
    if _stemmer is None:
        from nltk.stem import PorterStemmer
        _stemmer = PorterStemmer()
    return _stemmer


__all__ = [
    "clean_text",
    "clean_many",
]


def clean_text(
    text: Optional[str],
    *,
    lowercase: bool = True,
    remove_urls: bool = True,
    remove_emails: bool = True,
    remove_html: bool = True,
    remove_non_ascii: bool = True,
    remove_numbers: bool = True,
    remove_punctuation: bool = True,
    remove_stopwords: bool = True,
    apply_stemming: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    """
    Clean a single text string with sensible NLP defaults.

    Parameters
    ----------
    text : str | None
        Input text to normalize. Non-string values are treated as empty.
    lowercase : bool
        Convert to lowercase.
    remove_urls : bool
        Remove URL-like substrings.
    remove_emails : bool
        Remove email-like substrings.
    remove_html : bool
        Strip HTML tags.
    remove_non_ascii : bool
        Strip non-ASCII characters.
    remove_numbers : bool
        Remove numeric characters.
    remove_punctuation : bool
        Remove punctuation characters.
    remove_stopwords : bool
        Remove English stopwords (requires nltk).
    apply_stemming : bool
        Apply Porter stemming to each token (requires nltk).
    collapse_whitespace : bool
        Replace runs of whitespace with a single space and strip ends.

    Returns
    -------
    str
        The normalized text (possibly empty string).
    """
    if not isinstance(text, str):
        return ""

    s = text

    if lowercase:
        s = s.lower()
    if remove_html:
        s = HTML_RE.sub(" ", s)
    if remove_urls:
        s = URL_RE.sub(" ", s)
    if remove_emails:
        s = EMAIL_RE.sub(" ", s)
    if remove_non_ascii:
        s = NON_ASCII_RE.sub(" ", s)
    if remove_numbers:
        s = NUMBERS_RE.sub(" ", s)
    if remove_punctuation:
        s = PUNCTUATION_RE.sub(" ", s)
    if collapse_whitespace:
        s = EXTRA_SPACE_RE.sub(" ", s).strip()

    if remove_stopwords or apply_stemming:
        tokens = s.split()
        if remove_stopwords:
            sw = _get_stopwords()
            tokens = [t for t in tokens if t not in sw]
        if apply_stemming:
            stemmer = _get_stemmer()
            tokens = [stemmer.stem(t) for t in tokens]
        s = " ".join(tokens)

    return s


def clean_many(
    texts: Sequence[Optional[str]],
    **kwargs,
) -> List[str]:
    """
    Vectorized convenience to clean a list/sequence of texts.

    Parameters
    ----------
    texts : sequence of str | None
        Iterable of raw texts.
    **kwargs
        Passed through to `clean_text`.

    Returns
    -------
    list[str]
        Cleaned strings, same order as input.
    """
    return [clean_text(t, **kwargs) for t in texts]
