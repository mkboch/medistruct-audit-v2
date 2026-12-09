"""Deterministic clinical-context rules (NegEx-style windows plus section priors).

Used by baseline B (lexical + rules), by the selective router, and by the independent
source-finding inventory. No language model is involved."""
from __future__ import annotations

import re

from . import lexicon as L
from .schema import MED_OFF_AT_DISCHARGE, MED_ON_AT_DISCHARGE

HIST_SECTIONS = {"past_medical_history", "past_surgical_history"}
FAMILY_SECTIONS = {"family_history"}


def _has(cues, window: str) -> list[str]:
    w = " " + L.norm(window) + " "
    return [c for c in cues if (" " + L.norm(c) + " ") in w]


def _windows(sentence: str, s: int, e: int, pre_tokens: int = 8, post_tokens: int = 6) -> tuple[str, str]:
    pre = sentence[:s]
    br = list(L.CLAUSE_BREAKS.finditer(pre))
    if br:
        pre = pre[br[-1].end():]
    post = sentence[e:]
    m = L.CLAUSE_BREAKS.search(post)
    if m:
        post = post[:m.start()]
    return " ".join(pre.split()[-pre_tokens:]), " ".join(post.split()[:post_tokens])


def infer_context(sentence: str, s: int, e: int, section: str, category: str) -> dict:
    """Attributes of the concept occupying sentence[s:e]. Returns attributes and the cues fired."""
    pre, post = _windows(sentence, s, e)
    cues = {
        "negation": _has(L.NEGATION_PRE, pre) + _has(L.NEGATION_POST, post),
        "uncertain": _has(L.UNCERTAIN_PRE, pre) + _has(L.UNCERTAIN_POST, post),
        "historical": _has(L.HISTORICAL_PRE, pre),
        "resolved": _has(L.RESOLVED_PRE, pre) + _has(L.RESOLVED_POST, post),
        "family": _has(L.FAMILY_PRE, pre) + _has(L.FAMILY_PRE, post),
        "future": _has(L.FUTURE_PRE, pre),
    }
    if cues["resolved"]:   # "resolved" is not a negation of the concept having existed
        cues["negation"] = [c for c in cues["negation"] if "resolved" not in c]
    attrs = {"polarity": "present", "temporality": "current", "experiencer": "patient",
             "certainty": "confirmed" if category == "diagnosis" else "not_applicable",
             "medication_status": "not_applicable"}
    if category == "symptom":
        attrs["certainty"] = "unknown"
    if cues["family"] or section in FAMILY_SECTIONS:
        attrs["experiencer"] = "family"
    if cues["negation"]:
        attrs["polarity"] = "absent"
        if category == "diagnosis":
            attrs["certainty"] = "ruled_out"
    elif cues["uncertain"]:
        attrs["polarity"] = "uncertain"
        if category == "diagnosis":
            attrs["certainty"] = "suspected"
    if cues["resolved"]:
        attrs["temporality"] = "resolved"
    elif cues["historical"] or section in HIST_SECTIONS:
        attrs["temporality"] = "historical"
    elif cues["future"]:
        attrs["temporality"] = "future"
    if category == "medication":
        attrs.update(certainty="not_applicable", medication_status=med_status_from_sentence(sentence, section))
    return {"attrs": attrs, "cues": {k: v for k, v in cues.items() if v}}


def med_status_from_sentence(sentence: str, section: str) -> str:
    cues = {k: _has(v, sentence) for k, v in (("stopped", L.MED_STOP), ("held", L.MED_HOLD),
                                              ("changed", L.MED_CHANGE), ("started", L.MED_START),
                                              ("continued", L.MED_CONTINUE))}
    for k in ("stopped", "held", "changed", "started", "continued"):
        if cues[k]:
            return k
    if section == "discharge_medications":
        return "discharge"
    if section == "medications_on_admission":
        return "home"
    return "unknown"


def any_context_cue(sentence: str, s: int, e: int, category: str) -> bool:
    """True if any context cue that could change meaning fires near the mention (router safety)."""
    pre, post = _windows(sentence, s, e, pre_tokens=10, post_tokens=8)
    groups = [L.NEGATION_PRE, L.UNCERTAIN_PRE, L.HISTORICAL_PRE, L.RESOLVED_PRE, L.FAMILY_PRE, L.FUTURE_PRE]
    if any(_has(g, pre) for g in groups) or _has(L.NEGATION_POST + L.UNCERTAIN_POST + L.RESOLVED_POST, post):
        return True
    if category == "medication":
        return bool(_has(L.MED_STOP + L.MED_HOLD + L.MED_CHANGE + L.MED_START, sentence))
    return False


# A dose is a number followed by a unit. The number may carry thousands separators ("1,000 mg"); the look-behind
# stops a match from starting inside a number (e.g. at the "000" of "1,000 mg").
_DOSE_RE = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(mg|mcg|g|units?|ml|meq)\b",
                      re.IGNORECASE)
_TO_MG = {"mg": 1.0, "mcg": 0.001, "g": 1000.0}


def _dose_parts(s: str) -> tuple[float, str] | None:
    m = _DOSE_RE.search(s or "")
    return (float(m.group(1).replace(",", "")), m.group(2).lower().rstrip("s")) if m else None


def dose_value(s: str) -> str:
    """First stated dose as '<value> <unit>' in the unit as written (e.g. '1,000 mg' -> '1000 mg')."""
    p = _dose_parts(s)
    if not p:
        return ""
    v = f"{p[0]:g}"
    if "e" in v:   # never use exponent notation: the string must re-parse to the same dose
        v = f"{p[0]:.6f}".rstrip("0").rstrip(".")
    return f"{v} {p[1]}"


def dose_canonical(s: str) -> tuple[float, str] | None:
    """Dose for comparison: mass units in mg (g and mcg converted), other units as written."""
    p = _dose_parts(s)
    if not p:
        return None
    v, u = p
    if u in _TO_MG:
        return round(v * _TO_MG[u], 6), "mg"
    return round(v, 6), u


def same_dose(x: str, y: str) -> bool | None:
    """True/False when both strings state a dose; None when either does not."""
    a, b = dose_canonical(x), dose_canonical(y)
    return None if a is None or b is None else a == b


def material_mismatches(asserted: dict, reference: dict, category: str) -> list[str]:
    """Clinically material attribute disagreements. 'unknown' on either side is never a mismatch.
    Medication status is compared on the coarse on/off-at-discharge state; dose only when both are
    stated."""
    out = []

    def known(v):
        return v not in (None, "", "unknown", "not_applicable")

    a, r = asserted, reference
    if known(a.get("polarity")) and known(r.get("polarity")) and a["polarity"] != r["polarity"]:
        out.append("polarity")
    if category in ("symptom", "diagnosis"):
        ta, tr = a.get("temporality"), r.get("temporality")
        if known(ta) and known(tr) and ta != tr:
            out.append("temporality")
    if category == "diagnosis":
        ca, cr = a.get("certainty"), r.get("certainty")
        if known(ca) and known(cr) and ca != cr:
            out.append("certainty")
    ea, er = a.get("experiencer"), r.get("experiencer")
    if known(ea) and known(er) and ea != er:
        out.append("experiencer")
    if category == "medication":
        def coarse(v):
            return "on" if v in MED_ON_AT_DISCHARGE else "off" if v in MED_OFF_AT_DISCHARGE else None
        sa, sr = coarse(a.get("medication_status")), coarse(r.get("medication_status"))
        if sa and sr and sa != sr:
            out.append("medication_status")
        if same_dose(a.get("dose", ""), r.get("dose", "")) is False:
            out.append("dose")
    return out


REASON_FOR = {"polarity": "negation_mismatch", "temporality": "temporality_mismatch",
              "certainty": "certainty_mismatch", "experiencer": "experiencer_mismatch",
              "medication_status": "medication_status_mismatch", "dose": "dose_mismatch"}
