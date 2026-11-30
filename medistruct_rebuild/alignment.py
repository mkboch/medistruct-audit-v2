"""Stage 1 of BCSV: inexpensive lexical alignment between a concept and source passages.

A lexical match is only a *candidate*: it never implies semantic support by itself."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import lexicon as L
from .textproc import Sentence

_REV = {}
for _abbr, _full in L.ABBREVIATIONS.items():
    _REV.setdefault(_full, set()).add(_abbr)


def variants(concept: str, category: str) -> list[str]:
    """Surface variants: the concept, its abbreviation expansion, known abbreviations of the expansion,
    and for medications the base drug name."""
    v = {L.norm(concept)}
    ex = L.expand(concept)
    v.add(ex)
    v |= _REV.get(ex, set())
    if category == "medication":
        b = L.med_base(concept)
        if b:
            v.add(b)
    return sorted((x for x in v if x), key=len, reverse=True)


@dataclass
class Candidate:
    sentence_idx: int
    start: int                 # view offsets of the matched span (exact/alias) or of the sentence
    end: int
    section: str
    match_type: str            # exact | alias | fuzzy
    score: float
    span_in_sentence: tuple[int, int] | None = None
    context_idx: list[int] = field(default_factory=list)


def retrieve(concept: str, category: str, sents: list[Sentence], k: int = 4, fuzzy_min: float = 0.5) -> list[Candidate]:
    """Top-k candidate passages for a concept. Exact matches first (by order in the note), then alias,
    then token-overlap matches."""
    vs = variants(concept, category)
    exact_norm = L.norm(concept)
    ctoks = L.content_tokens(concept)
    out: list[Candidate] = []
    for s in sents:
        hit = None
        for v in vs:
            m = L.tokens_match(v, s.text)
            if m:
                hit = (v, m[0])
                break
        if hit:
            v, (a, b) = hit
            mt = "exact" if v == exact_norm else "alias"
            out.append(Candidate(s.idx, s.start + a, s.start + b, s.section, mt, 1.0 if mt == "exact" else 0.9,
                                 (a, b), [s.idx - 1] if s.idx > 0 else []))
            continue
        if ctoks:
            stoks = L.content_tokens(s.text)
            ov = len(ctoks & stoks) / len(ctoks)
            if category == "medication":
                b = L.med_base(concept)
                if b and b.split()[0] in stoks:
                    ov = max(ov, 0.75)
            if ov >= fuzzy_min:
                out.append(Candidate(s.idx, s.start, s.end, s.section, "fuzzy", round(0.8 * ov, 3), None,
                                     [s.idx - 1] if s.idx > 0 else []))
    out.sort(key=lambda c: (-c.score, c.sentence_idx))
    return out[:k]


def passage_text(c: Candidate, sents: list[Sentence], max_chars: int = 400) -> str:
    """Candidate sentence with up to one preceding line as context (list headers such as
    'Negative for:' often sit on the previous line)."""
    parts = [sents[i].text for i in c.context_idx if 0 <= i < len(sents)] + [sents[c.sentence_idx].text]
    t = " / ".join(parts)
    return t if len(t) <= max_chars else t[-max_chars:]


def concept_match(a: str, b: str, category: str) -> float:
    """Similarity of two concept strings (used to pair extracted assertions with reference or inventory
    findings): 1.0 exact/alias, med base-name match 0.9, else content-token Dice."""
    if L.norm(a) == L.norm(b) or L.expand(a) == L.expand(b):
        return 1.0
    va, vb = set(variants(a, category)), set(variants(b, category))
    if va & vb:
        return 0.95
    if category == "medication":
        ba, bb = L.med_base(a), L.med_base(b)
        if ba and bb and (ba == bb or ba.split()[0] == bb.split()[0]):
            return 0.9
    ta, tb = L.content_tokens(a), L.content_tokens(b)
    if not ta or not tb:
        return 0.0
    return round(2 * len(ta & tb) / (len(ta) + len(tb)), 3)
