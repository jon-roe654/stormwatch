"""Complaint / gazetteer text normaliser (SPEC 5.3 step 1).

Problem: map the many spellings of one place ("4th crs rd", "4 cross road",
"Jayanagara") to a single canonical token string so exact matching can work.

Idea: lowercase, split on non-alphanumerics, rejoin "4 th" -> "4th", add the ordinal
suffix to bare numbers that precede a street word ("4 cross" -> "4th cross"), expand
abbreviations from a dictionary and map transliteration variants (hally -> halli,
nagara -> nagar). The same function is applied to gazetteer terms and complaints.

Time: O(n) in the text length. Space: O(n).
"""

from __future__ import annotations

import re

ABBREVIATIONS: dict[str, str] = {
    "crs": "cross", "x": "cross", "cr": "cross", "rd": "road", "mn": "main",
    "mn.": "main", "nr": "near", "opp": "opposite", "st": "street", "ln": "lane",
    "blk": "block", "bk": "block", "hosp": "hospital", "ave": "avenue", "jn": "junction",
    "jnc": "junction", "stn": "station", "extn": "extension", "lyt": "layout",
}
TRANSLITERATIONS: dict[str, str] = {
    "hally": "halli", "halle": "halli", "nagara": "nagar", "nagr": "nagar",
    "jayanagara": "jayanagar", "pura": "pur", "puram": "pur", "palya": "palya",
    "palaya": "palya", "layout": "layout", "beedi": "street", "rasthe": "road",
    "raste": "road",
}
STREET_WORDS = frozenset({"cross", "main", "road", "street", "lane", "block", "stage",
                          "phase", "sector"})
_TOKEN = re.compile(r"[a-z0-9]+")
_ORDINAL = re.compile(r"^\d+(st|nd|rd|th)$")


def ordinal(n: int) -> str:
    """1 -> '1st', 2 -> '2nd', 11 -> '11th', 23 -> '23rd'."""
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def tokens(text: str) -> list[str]:
    """Normalised tokens of text."""
    raw = _TOKEN.findall(str(text).lower())
    out: list[str] = []
    i = 0
    while i < len(raw):
        t = raw[i]
        if t.isdigit() and i + 1 < len(raw) and raw[i + 1] in ("st", "nd", "rd", "th"):
            t = t + raw[i + 1]  # "4 th" -> "4th"; must run before "rd" -> "road"
            i += 1
        out.append(t)
        i += 1
    out = [ABBREVIATIONS.get(t, t) if not _ORDINAL.match(t) else t for t in out]
    out = [TRANSLITERATIONS.get(t, t) for t in out]
    for j, t in enumerate(out):  # "4 cross" -> "4th cross", "28 b main" -> "28th b main"
        if not t.isdigit() or j + 1 >= len(out):
            continue
        nxt = out[j + 1]
        lettered = len(nxt) == 1 and nxt.isalpha() and j + 2 < len(out) \
            and out[j + 2] in STREET_WORDS
        if nxt in STREET_WORDS or lettered:
            out[j] = ordinal(int(t))
    return out


def normalise(text: str) -> str:
    """Canonical space-separated form of text."""
    return " ".join(tokens(text))
