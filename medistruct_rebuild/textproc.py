"""Text views, sections and sentences with character offsets.

Three text versions are kept distinct (see METHODS.md):
  source      the original note as stored
  view        the processed extraction view (whitespace-normalised, optionally truncated)
  model_text  exactly what was sent to the model for a given attempt (== view for that attempt)
All offsets produced by the rebuild refer to the view of the attempt whose output was selected.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

SECTION_HEADERS = [
    "CHIEF COMPLAINT", "HISTORY OF PRESENT ILLNESS", "HPI", "REVIEW OF SYSTEMS", "PAST MEDICAL HISTORY",
    "PAST SURGICAL HISTORY", "SOCIAL HISTORY", "FAMILY HISTORY", "ALLERGIES", "PHYSICAL EXAM",
    "PERTINENT RESULTS", "BRIEF HOSPITAL COURSE", "HOSPITAL COURSE", "ASSESSMENT AND PLAN",
    "MEDICATIONS ON ADMISSION", "ADMISSION MEDICATIONS", "DISCHARGE MEDICATIONS", "DISCHARGE DISPOSITION",
    "DISCHARGE DIAGNOSES", "DISCHARGE DIAGNOSIS", "DISCHARGE CONDITION", "DISCHARGE INSTRUCTIONS",
    "FOLLOWUP INSTRUCTIONS",
]
SECTION_KEY = {h: re.sub(r"[^a-z]+", "_", h.lower()).strip("_") for h in SECTION_HEADERS}
SECTION_KEY.update({"HPI": "history_of_present_illness", "HOSPITAL COURSE": "brief_hospital_course",
                    "DISCHARGE DIAGNOSIS": "discharge_diagnoses", "ADMISSION MEDICATIONS": "medications_on_admission"})
_HEADER_RE = re.compile(r"(?m)^[ \t]*(" + "|".join(sorted(map(re.escape, SECTION_HEADERS), key=len, reverse=True))
                        + r")[ \t]*:", re.IGNORECASE)


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def normalize_ws(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


@dataclass(frozen=True)
class Section:
    key: str
    start: int
    end: int


@dataclass(frozen=True)
class Sentence:
    idx: int
    start: int
    end: int
    section: str
    text: str


def sections(text: str) -> list[Section]:
    """Header-delimited sections (headers must start a line and end with a colon)."""
    hits = [(m.start(), SECTION_KEY[m.group(1).upper()]) for m in _HEADER_RE.finditer(text)]
    if not hits:
        return [Section("unknown", 0, len(text))]
    out = []
    if hits[0][0] > 0:
        out.append(Section("preamble", 0, hits[0][0]))
    for i, (s, k) in enumerate(hits):
        e = hits[i + 1][0] if i + 1 < len(hits) else len(text)
        out.append(Section(k, s, e))
    return out


def section_at(secs: list[Section], pos: int) -> str:
    for s in secs:
        if s.start <= pos < s.end:
            return s.key
    return "unknown"


_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9\-•*(])|\n+")


def sentences(text: str) -> list[Sentence]:
    """Sentence/line segmentation with offsets. List items and lines are separate units, which suits
    discharge summaries where medication and diagnosis lists are line-based."""
    secs = sections(text)
    out, pos = [], 0
    for m in list(_SPLIT_RE.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        chunk = text[pos:end]
        lead = len(chunk) - len(chunk.lstrip())
        s, e = pos + lead, pos + len(chunk.rstrip())
        if e > s:
            out.append(Sentence(len(out), s, e, section_at(secs, s), text[s:e]))
        pos = m.end() if m else len(text)
    return out


def build_view(note: str, max_chars: int = 60000) -> tuple[str, dict]:
    """Whitespace-normalised full note in original order; head/tail truncation only above max_chars.
    Unlike the historical view, sections are not reordered, so offsets keep reading order."""
    full = normalize_ws(note)
    meta = {"source_chars": len(note or ""), "view_chars": len(full), "max_chars": max_chars,
            "truncated": False, "source_sha256": sha256(note or ""), "strategy": "full_normalized"}
    if len(full) > max_chars:
        head = int(max_chars * 0.7)
        full = full[:head] + "\n\n[...TRUNCATED...]\n\n" + full[-(max_chars - head):]
        meta.update(truncated=True, strategy="full_normalized+head_tail")
    meta["view_sha256"] = sha256(full)
    meta["model_text_chars"] = len(full)
    return full, meta


def locate_quote(view: str, quote: str) -> tuple[int, int] | None:
    """Offsets of an evidence quote in the view: exact, then case-insensitive, then whitespace-tolerant."""
    q = (quote or "").strip()
    if not q:
        return None
    i = view.find(q)
    if i >= 0:
        return i, i + len(q)
    i = view.lower().find(q.lower())
    if i >= 0:
        return i, i + len(q)
    toks = [re.escape(t) for t in q.split()]
    if not toks:
        return None
    m = re.search(r"\s+".join(toks), view, re.IGNORECASE)
    return (m.start(), m.end()) if m else None
