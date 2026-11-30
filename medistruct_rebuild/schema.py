"""Clinical assertion representation and the JSON schemas used for structured model outputs.

An *assertion* is one clinical statement about a concept together with its clinical context:
polarity, temporality, diagnostic certainty, experiencer and (for medications) status. The legacy
MediStruct schema stored plain strings; `legacy_to_assertions` converts those without inventing
status (all attributes become ``unknown``).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "assertion-v1"

CATEGORIES = ("symptom", "diagnosis", "medication")
POLARITY = ("present", "absent", "uncertain", "unknown")
TEMPORALITY = ("current", "historical", "resolved", "future", "unknown")
CERTAINTY = ("confirmed", "suspected", "ruled_out", "unknown", "not_applicable")
EXPERIENCER = ("patient", "family", "other", "unknown")
MED_STATUS = ("started", "continued", "stopped", "held", "changed", "home", "discharge",
              "active", "unknown", "not_applicable")
# coarse medication state at discharge, used for tolerant scoring
MED_ON_AT_DISCHARGE = {"started", "continued", "changed", "discharge", "active"}
MED_OFF_AT_DISCHARGE = {"stopped", "held"}

FORWARD_LABELS = ("supported", "contradicted", "not_established", "ambiguous")
REVERSE_LABELS = ("covered_correctly", "covered_incorrect_context", "missing", "out_of_scope",
                  "ambiguous")
REASON_CODES = ("consistent", "negation_mismatch", "temporality_mismatch", "certainty_mismatch",
                "experiencer_mismatch", "medication_status_mismatch", "dose_mismatch", "not_found",
                "conflicting_statements", "insufficient_context", "other")
CONFIDENCE = ("high", "medium", "low")

ATTRIBUTES = ("polarity", "temporality", "certainty", "experiencer", "medication_status")
ENUMS = {"category": CATEGORIES, "polarity": POLARITY, "temporality": TEMPORALITY,
         "certainty": CERTAINTY, "experiencer": EXPERIENCER, "medication_status": MED_STATUS}


@dataclass
class Assertion:
    assertion_id: str
    category: str
    concept: str
    polarity: str = "unknown"
    temporality: str = "unknown"
    certainty: str = "unknown"
    experiencer: str = "unknown"
    medication_status: str = "not_applicable"
    dose: str = ""
    route: str = ""
    frequency: str = ""
    source_section: str = "unknown"
    evidence_start: int | None = None
    evidence_end: int | None = None
    evidence_quote: str = ""          # kept only inside the restricted environment
    origin: str = "model"             # model | legacy | gold | synthetic_error | inventory

    def __post_init__(self):
        for k, allowed in ENUMS.items():
            v = getattr(self, k)
            if v not in allowed:
                raise ValueError(f"{k}={v!r} not in {allowed}")
        if self.category != "medication" and self.medication_status != "not_applicable":
            raise ValueError("medication_status only applies to medications")
        if self.category == "medication" and self.certainty not in ("not_applicable", "unknown"):
            raise ValueError("certainty does not apply to medications")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Assertion":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def coerce_assertion(raw: dict, assertion_id: str, origin: str = "model") -> Assertion:
    """Build an Assertion from model output, mapping out-of-vocabulary values to unknown
    (never to a guessed clinical status)."""
    d = {k: raw.get(k) for k in ("category", "concept", "polarity", "temporality", "certainty",
                                  "experiencer", "medication_status", "dose", "route", "frequency",
                                  "evidence_quote", "source_section")}
    cat = str(d.get("category") or "").strip().lower()
    cat = {"symptoms": "symptom", "diagnoses": "diagnosis", "medications": "medication"}.get(cat, cat)
    if cat not in CATEGORIES:
        raise ValueError(f"unknown category {cat!r}")
    out = {"assertion_id": assertion_id, "category": cat, "concept": str(d.get("concept") or "").strip(),
           "origin": origin}
    if not out["concept"]:
        raise ValueError("empty concept")
    for k in ("polarity", "temporality", "certainty", "experiencer", "medication_status"):
        v = str(d.get(k) or "unknown").strip().lower()
        out[k] = v if v in ENUMS[k] else "unknown"
    if cat == "medication":
        out["certainty"] = "not_applicable"
        if out["medication_status"] == "not_applicable":
            out["medication_status"] = "unknown"
    else:
        out["medication_status"] = "not_applicable"
        if out["certainty"] == "not_applicable" and cat == "diagnosis":
            out["certainty"] = "unknown"
    for k in ("dose", "route", "frequency", "evidence_quote", "source_section"):
        out[k] = str(d.get(k) or ("unknown" if k == "source_section" else "")).strip()
    return Assertion(**out)


def legacy_to_assertions(record: dict, prefix: str = "L") -> list[Assertion]:
    """Convert a legacy {symptoms, diagnoses, medications} record of plain strings.

    Documented interpretation (see docs/rebuild_2026/METHODS.md): the legacy arrays are *mention
    lists*. A string tells us that the concept was mentioned, not whether it was present, current,
    confirmed or active, so every clinical attribute is ``unknown``. Scoring code treats ``unknown``
    as "not asserted" rather than as a correct or incorrect status."""
    out = []
    for field_name, cat in (("symptoms", "symptom"), ("diagnoses", "diagnosis"), ("medications", "medication")):
        for i, s in enumerate(record.get(field_name) or []):
            if isinstance(s, str) and s.strip():
                out.append(Assertion(assertion_id=f"{prefix}{cat[0]}{i}", category=cat, concept=s.strip(),
                                     medication_status="unknown" if cat == "medication" else "not_applicable",
                                     certainty="not_applicable" if cat == "medication" else "unknown",
                                     origin="legacy"))
    return out


def assertions_to_legacy(assertions: list[Assertion], policy: str = "mention") -> dict:
    """Project assertions back to legacy string arrays.

    policy="mention": every assertion of the category (what the legacy schema recorded).
    policy="affirmed": only patient-experienced, non-negated, not ruled-out, current or unknown-time
    items, and medications not stopped or held at discharge."""
    out = {"symptoms": [], "diagnoses": [], "medications": []}
    key = {"symptom": "symptoms", "diagnosis": "diagnoses", "medication": "medications"}
    for a in assertions:
        if policy == "affirmed":
            if a.polarity in ("absent",) or a.experiencer in ("family", "other"):
                continue
            if a.category == "diagnosis" and a.certainty == "ruled_out":
                continue
            if a.category in ("symptom", "diagnosis") and a.temporality in ("historical", "resolved", "future"):
                continue
            if a.category == "medication" and a.medication_status in MED_OFF_AT_DISCHARGE:
                continue
        if a.concept not in out[key[a.category]]:
            out[key[a.category]].append(a.concept)
    return out


# ------------------------------------------------------------------ JSON schemas for model output
_ASSERTION_ITEM = {
    "type": "object",
    "additionalProperties": False,
    "required": ["category", "concept", "polarity", "temporality", "certainty", "experiencer",
                 "medication_status", "dose", "route", "frequency", "evidence_quote"],
    "properties": {
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "concept": {"type": "string", "minLength": 1, "maxLength": 120},
        "polarity": {"type": "string", "enum": list(POLARITY)},
        "temporality": {"type": "string", "enum": list(TEMPORALITY)},
        "certainty": {"type": "string", "enum": list(CERTAINTY)},
        "experiencer": {"type": "string", "enum": list(EXPERIENCER)},
        "medication_status": {"type": "string", "enum": list(MED_STATUS)},
        "dose": {"type": "string", "maxLength": 60},
        "route": {"type": "string", "maxLength": 30},
        "frequency": {"type": "string", "maxLength": 40},
        "evidence_quote": {"type": "string", "maxLength": 300},
    },
}

EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["assertions", "assessment_summary"],
    "properties": {
        "assertions": {"type": "array", "maxItems": 80, "items": _ASSERTION_ITEM},
        "assessment_summary": {"type": "string", "minLength": 1, "maxLength": 1200},
    },
}

FORWARD_ITEM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["assertion_id", "label", "polarity", "temporality", "certainty", "experiencer",
                 "medication_status", "evidence_passages", "confidence", "reason_code"],
    "properties": {
        "assertion_id": {"type": "string"},
        "label": {"type": "string", "enum": list(FORWARD_LABELS)},
        "polarity": {"type": "string", "enum": list(POLARITY)},
        "temporality": {"type": "string", "enum": list(TEMPORALITY)},
        "certainty": {"type": "string", "enum": list(CERTAINTY)},
        "experiencer": {"type": "string", "enum": list(EXPERIENCER)},
        "medication_status": {"type": "string", "enum": list(MED_STATUS)},
        "evidence_passages": {"type": "array", "items": {"type": "integer", "minimum": 0}, "maxItems": 6},
        "confidence": {"type": "string", "enum": list(CONFIDENCE)},
        "reason_code": {"type": "string", "enum": list(REASON_CODES)},
    },
}
FORWARD_SCHEMA = FORWARD_ITEM_SCHEMA
FORWARD_BATCH_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["results"],
                        "properties": {"results": {"type": "array", "items": FORWARD_ITEM_SCHEMA}}}

REVERSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["finding_id", "label", "matched_assertion_ids", "confidence", "reason_code"],
    "properties": {
        "finding_id": {"type": "string"},
        "label": {"type": "string", "enum": list(REVERSE_LABELS)},
        "matched_assertion_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "confidence": {"type": "string", "enum": list(CONFIDENCE)},
        "reason_code": {"type": "string", "enum": list(REASON_CODES)},
    },
}

_READ_PROPS = {
    "polarity": {"type": "string", "enum": list(POLARITY)},
    "temporality": {"type": "string", "enum": list(TEMPORALITY)},
    "certainty": {"type": "string", "enum": list(CERTAINTY)},
    "experiencer": {"type": "string", "enum": list(EXPERIENCER)},
    "medication_status": {"type": "string", "enum": list(MED_STATUS)},
    "dose": {"type": "string", "maxLength": 40},
}
# "blind" forward reading: the model is NOT shown the asserted attributes, only the concept
READ_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["mentioned", "conflicting", *_READ_PROPS, "evidence_passages", "confidence"],
    "properties": {"mentioned": {"type": "boolean"}, "conflicting": {"type": "boolean"}, **_READ_PROPS,
                   "evidence_passages": {"type": "array", "items": {"type": "integer", "minimum": 0}, "maxItems": 6},
                   "confidence": {"type": "string", "enum": list(CONFIDENCE)}},
}
# "blind" reverse reading: which extracted concepts refer to the finding + what the passage says about it
REVERSE_READ_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["stated_for_patient", "matched_assertion_ids", *_READ_PROPS, "confidence"],
    "properties": {"stated_for_patient": {"type": "boolean"},
                   "matched_assertion_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                   **_READ_PROPS, "confidence": {"type": "string", "enum": list(CONFIDENCE)}},
}

# "combo" reverse: judge decision on coverage + the model's reading of the finding's context
REVERSE_COMBO_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["finding_id", "label", "matched_assertion_ids", *_READ_PROPS, "confidence", "reason_code"],
    "properties": {"finding_id": {"type": "string"}, "label": {"type": "string", "enum": list(REVERSE_LABELS)},
                   "matched_assertion_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                   **_READ_PROPS, "confidence": {"type": "string", "enum": list(CONFIDENCE)},
                   "reason_code": {"type": "string", "enum": list(REASON_CODES)}},
}

FINDINGS_LIST_SCHEMA = {  # optional second-pass source-finding inventory by an independent model
    "type": "object", "additionalProperties": False, "required": ["findings"],
    "properties": {"findings": {"type": "array", "maxItems": 80, "items": {
        "type": "object", "additionalProperties": False,
        "required": ["category", "concept", "polarity", "temporality", "experiencer", "medication_status"],
        "properties": {"category": {"type": "string", "enum": list(CATEGORIES)},
                       "concept": {"type": "string", "minLength": 1, "maxLength": 120},
                       "polarity": {"type": "string", "enum": list(POLARITY)},
                       "temporality": {"type": "string", "enum": list(TEMPORALITY)},
                       "experiencer": {"type": "string", "enum": list(EXPERIENCER)},
                       "medication_status": {"type": "string", "enum": list(MED_STATUS)}}}}}}


def strict_copy(schema: dict) -> dict:
    return copy.deepcopy(schema)
