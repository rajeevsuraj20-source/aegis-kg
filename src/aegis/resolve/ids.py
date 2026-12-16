"""Identifier normalisation and OCR-tolerant matching.

Design rules (and why):
  * Normalise by upper-casing and deleting every non-alphanumeric character:
    "P.S.04-A", "PS-04A", "ps04a" -> "PS04A". Punctuation and case carry no
    identity in this package (the register itself lists "PS04A" as an alias).
  * NEVER fuzzy-match ordinary text. PS04 and PS40 are one transposition apart
    and are different sensors; an edit-distance matcher would merge them.
  * For OCR text only, allow repairs drawn from Tesseract's known confusions
    (l/I/| -> 1, O/o -> 0) and, failing that, deleting ONE confusable glyph
    (Tesseract inserts an 'l' before '1' in this HMI font: "Al19" for "A19").
    A repair is accepted only if it yields exactly one known identifier, and it is
    logged with a reduced confidence. Transpositions are never tried.
"""
from __future__ import annotations

import re

ID_TOKEN = re.compile(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9]*(?:[.\-][A-Za-z0-9]+)*)")
CONFUSABLE = {"l": "1", "I": "1", "|": "1", "i": "1", "O": "0", "o": "0"}


def norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def looks_like_id(s: str) -> bool:
    """Short token mixing letters and digits, e.g. PS-04A, IV21, A17, ECN-1042, AEG-OM-700."""
    n = norm(s)
    return bool(n) and len(n) <= 12 and any(c.isdigit() for c in n) and n[0].isalpha() and " " not in s.strip()


def id_tokens(text: str):
    for m in ID_TOKEN.finditer(text):
        tok = m.group(1).rstrip(".-")
        if any(c.isdigit() for c in tok):
            yield tok, m.start(1), m.start(1) + len(tok)


def ocr_candidates(token: str) -> list[tuple[str, str, float]]:
    """Return (normalised candidate, repair description, confidence factor)."""
    if not token or not token[0].isalpha():
        return []
    head, tail = token[0], token[1:]          # an identifier never starts with a digit
    out = []
    mapped = "".join(CONFUSABLE.get(c, c) for c in tail)
    if mapped != tail:
        out.append((norm(head + mapped), f"OCR confusion map {token!r}->{head + mapped!r}", 0.75))
    for i, c in enumerate(tail):
        if c in CONFUSABLE or c == "1":
            t2 = tail[:i] + tail[i + 1:]
            t2m = "".join(CONFUSABLE.get(ch, ch) for ch in t2)
            out.append((norm(head + t2m), f"OCR: dropped inserted glyph {c!r} ({token!r}->{head + t2m!r})", 0.6))
    seen, uniq = set(), []
    for c in out:
        if c[0] not in seen:
            seen.add(c[0])
            uniq.append(c)
    return uniq
