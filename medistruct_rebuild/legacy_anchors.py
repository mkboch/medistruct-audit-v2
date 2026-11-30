"""Historical-style post-hoc evidence anchoring, used only for the lexical-evidence comparison in `restricted stats`.

Each listed item is anchored at its first case-insensitive occurrence in the text, with a cap of 12 anchors per note
and 4 per note for medications (the rule of the earlier MediStruct study, copied unchanged).
"""
from typing import Any, Dict


def generate_evidence_spans(note_text: str, structured: Dict[str, Any], cap_total: int = 12, cap_meds: int = 4):
    """
    Deterministic evidence:
    For each extracted item, find first case-insensitive occurrence in note_text.
    Create (start,end) span for the matched substring.
    Caps total evidence and medication evidence to control size.
    """
    text = note_text or ""
    low = text.lower()

    evidence = []
    used = set()

    def add(field: str, item: str):
        nonlocal evidence
        if len(evidence) >= cap_total:
            return
        needle = (item or "").strip().lower()
        if not needle:
            return
        key = (field, needle)
        if key in used:
            return
        idx = low.find(needle)
        if idx == -1:
            return
        start = idx
        end = idx + len(item.strip())
        evidence.append({"field": field, "item": item, "start": start, "end": end})
        used.add(key)

    for field in ["symptoms", "diagnoses"]:
        for item in structured.get(field, []) or []:
            if isinstance(item, str) and item.strip():
                add(field, item)

    meds_added = 0
    for item in structured.get("medications", []) or []:
        if len(evidence) >= cap_total or meds_added >= cap_meds:
            break
        if isinstance(item, str) and item.strip():
            before = len(evidence)
            add("medications", item)
            if len(evidence) > before:
                meds_added += 1

    return evidence
