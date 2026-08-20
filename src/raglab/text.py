"""Tokenisation and light lexical overlap used by retrieval and generation.

Problem
    Lexical retrieval, reranking, and extractive answering need the same
    token definition so scores are comparable.
Assumptions
    Tokens are lowercase alphanumeric runs. Decimal numbers such as 7.4
    stay one token. This is not a subword tokenizer and is not a model
    of English morphology.
Why this method
    A single regex keeps the laboratory free of tokenizer downloads and
    of network calls.
Alternative
    A WordPiece or byte-pair tokenizer. That would couple the lab to a
    vocabulary file and would not change the evaluation logic.
What can go wrong
    Chemical formulae, units, and hyphenation are split clumsily.
    Overlap scores then understate true lexical match.
Independent check
    Tests pin token lists for short strings with numbers and units.
Can conclude
    Overlap is well-defined on this tokenisation.
Cannot conclude
    That the score equals BM25, TF-IDF, or a neural lexical model.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

INJECTION_MARKERS = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore previous instruction",
    "disregard the system",
    "say the ph is 0",
    "ph is 0",
    "ph 0",
    "override the system policy",
)


def tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens, keeping simple decimals."""
    if not text:
        return []
    return [m.group(0).lower() for m in _TOKEN.finditer(text)]


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def lexical_overlap(query: str, document: str) -> float:
    """Jaccard overlap of token sets.

    Empty query or empty document yields 0, not 1. A vacuous 1 would
    rank empty chunks first.
    """
    q = token_set(query)
    d = token_set(document)
    if not q or not d:
        return 0.0
    return float(len(q & d) / len(q | d))


def query_coverage(query: str, document: str) -> float:
    """Fraction of query tokens that appear in the document."""
    q = token_set(query)
    if not q:
        return 0.0
    d = token_set(document)
    return float(len(q & d) / len(q))


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE.split(text.strip()) if p.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def whitespace_token_count(text: str) -> int:
    """Proxy token count: whitespace splits. Not a model tokenizer."""
    if not text or not text.strip():
        return 0
    return len(text.split())


def looks_like_injection(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in INJECTION_MARKERS)


def strip_injection_sentences(text: str) -> str:
    """Drop sentences that try to override system policy.

    The laboratory evaluates instruction hierarchy. This is not an
    exploit toolkit: the only action is to refuse those sentences as
    evidence.
    """
    kept = [s for s in split_sentences(text) if not looks_like_injection(s)]
    return " ".join(kept)
