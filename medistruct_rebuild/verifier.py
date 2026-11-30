"""Bidirectional Clinical Semantic Verification (BCSV).

Forward  (faithfulness): is each extracted assertion supported by the source note?
Reverse  (completeness): is each eligible source finding represented in the extraction?

Systems
  A  lexical only            string presence (forward); string coverage (reverse)
  B  lexical + rules         A plus deterministic negation/temporality/certainty/experiencer/medication rules
  C  BCSV comprehensive      lexical retrieval + small local LLM on every item
  CS BCSV selective          rules accept clearly consistent, cue-free lexical matches; everything else to the LLM
  D  LLM without alignment   the LLM sees all note sentences instead of retrieved passages (ablation)
Forward-only (E) and reverse-only (F) ablations are obtained by running one direction.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import lexicon as L
from .alignment import concept_match, passage_text, retrieve
from .inventory import Finding, medication_inventory
from .llm import LLMError, LocalLLM, Usage
from .rules import REASON_FOR, any_context_cue, infer_context, material_mismatches
from .schema import (FORWARD_BATCH_SCHEMA, FORWARD_SCHEMA, READ_SCHEMA, REVERSE_COMBO_SCHEMA, REVERSE_READ_SCHEMA,
                     REVERSE_SCHEMA, Assertion)
from .textproc import Sentence, sections, sentences

PROMPT_VERSION = "bcsv-prompts-v1"

FWD_SYSTEM = ("You verify structured clinical assertions against numbered passages from the same patient's "
              "clinical note. Judge clinical meaning, not wording: negation, uncertainty, timing, who experienced "
              "the finding, and medication status at discharge. Answer with JSON only.")
FWD_RULES = """Labels:
- supported: the passages state this concept (or an equivalent term) with the same clinical meaning. Attributes given as "unknown" are not checked.
- contradicted: the passages mention the concept but with a different clinical meaning, for example denied or absent versus present; ruled out or only suspected versus confirmed; past or resolved versus current; a family member versus the patient; a medication stopped or held versus taken at discharge; a different dose.
- not_established: the passages do not mention the concept or an equivalent term.
- ambiguous: the passages contradict each other about this concept.
Medication status meanings: started, continued, changed, discharge and active mean the patient takes it after discharge; stopped and held mean the patient does not take it after discharge; home means listed only as an admission medication.
Report what the passages say for each attribute ("unknown" when not stated), the passage numbers you used as evidence, your confidence and one reason code."""

REV_SYSTEM = ("You check whether a clinical finding stated in a patient's note is represented in a structured "
              "extraction from the same note. Judge clinical meaning, not wording. Answer with JSON only.")
REV_RULES = """Labels:
- covered_correctly: an extracted assertion expresses this finding with a consistent clinical meaning (attributes given as "unknown" are not checked).
- covered_incorrect_context: an extracted assertion refers to this finding but with a different clinical meaning (negation, certainty, timing, experiencer, medication status at discharge, or dose).
- missing: no extracted assertion refers to this finding.
- out_of_scope: the passage does not actually state a current finding for the patient (for example it is denied, hypothetical, an instruction, or family history).
- ambiguous: the passage itself is contradictory or unclear.
Give the ids of matching extracted assertions (empty if none), your confidence and one reason code."""

ATTR_KEYS = ("polarity", "temporality", "certainty", "experiencer", "medication_status")

READ_SYSTEM = ("You read numbered passages from one patient's clinical note and report what they state about a "
               "given clinical concept. Report only what the passages say. Answer with JSON only.")
READ_RULES = """Report:
- mentioned: true if the passages mention this concept or an equivalent term (synonym, abbreviation, brand or generic name); false otherwise.
- conflicting: true if the passages make contradictory statements about it.
- polarity: present | absent (denied, negated, ruled out, not found) | uncertain (possible, suspected, on the differential) | unknown
- temporality: current (this admission or ongoing) | historical (past history) | resolved | future (conditional, instructions, risk) | unknown
- certainty: for diagnoses confirmed | suspected | ruled_out | unknown; otherwise not_applicable
- experiencer: patient | family (a relative has it) | other | unknown
- medication_status: for medications, its status at discharge: started | continued | changed (dose changed) | stopped | held | home (admission list only, not addressed) | unknown; otherwise not_applicable
- dose: the current dose if stated for a medication, else ""
- evidence_passages: numbers of the passages you used; confidence: high | medium | low
If the concept is not mentioned, set mentioned=false and the attributes to unknown / not_applicable."""

REV_READ_SYSTEM = ("You read a passage from a patient's clinical note about one clinical finding, and a numbered list of "
                   "concepts extracted from the same note. Answer with JSON only.")
REV_READ_RULES = """Report:
- stated_for_patient: true if the passage states this finding as a current or relevant finding for the patient (including suspected diagnoses and medications stopped or held); false if it is only denied, hypothetical, an instruction, or about a family member.
- matched_assertion_ids: ids of extracted concepts that refer to the same clinical entity (synonyms, abbreviations and brand/generic names count; a different disease or drug does not). Empty if none.
- polarity, temporality, certainty, experiencer, medication_status, dose: what the passage states about the finding, using
  polarity present | absent | uncertain | unknown; temporality current | historical | resolved | future | unknown;
  certainty (diagnoses) confirmed | suspected | ruled_out | unknown, otherwise not_applicable; experiencer patient | family | other | unknown;
  medication_status (medications) started | continued | changed | stopped | held | home | unknown, otherwise not_applicable.
- confidence: high | medium | low"""


def _assertion_block(a: Assertion) -> str:
    rows = [f"id: {a.assertion_id}", f"category: {a.category}", f"concept: {a.concept}"]
    rows += [f"{k}: {getattr(a, k)}" for k in ATTR_KEYS]
    if a.category == "medication" and a.dose:
        rows.append(f"dose: {a.dose}")
    return "\n".join(rows)


SECTION_FALLBACK = {
    "symptom": {"chief_complaint", "history_of_present_illness", "review_of_systems", "discharge_instructions"},
    "diagnosis": {"discharge_diagnoses", "brief_hospital_course", "assessment_and_plan", "past_medical_history",
                  "family_history", "history_of_present_illness"},
    "medication": {"medications_on_admission", "discharge_medications", "brief_hospital_course"},
}


@dataclass
class NoteContext:
    note_id: str
    view: str
    sents: list[Sentence] = field(default_factory=list)
    meds: dict = field(default_factory=dict)

    @classmethod
    def build(cls, note_id: str, view: str) -> "NoteContext":
        sents = sentences(view)
        meds = {m["concept"]: m for m in medication_inventory(view, sents, sections(view))}
        return cls(note_id, view, sents, meds)


def _passages_for(a: Assertion, ctx: NoteContext, k: int, no_alignment: bool, max_fallback: int = 24):
    if no_alignment:
        return [(i, s.section, s.text) for i, s in enumerate(ctx.sents)], "full_note"
    cands = retrieve(a.concept, a.category, ctx.sents, k=k)
    if cands:
        return [(c.sentence_idx, c.section, passage_text(c, ctx.sents)) for c in cands], "retrieved"
    secs = SECTION_FALLBACK[a.category]
    pool = [(s.idx, s.section, s.text) for s in ctx.sents if s.section in secs][:max_fallback]
    return pool, "section_fallback"


def _fmt_passages(ps) -> str:
    return "\n".join(f"[{j}] (section: {sec}) {txt}" for j, (_, sec, txt) in enumerate(ps)) or "(no passages)"


# ------------------------------------------------------------------------------ forward
def forward_rule(a: Assertion, ctx: NoteContext, use_rules: bool, strict_lexical: bool = False) -> dict:
    """Systems A (use_rules=False) and B (use_rules=True)."""
    if strict_lexical:   # A: historical-style case-insensitive substring presence
        present = a.concept.strip().lower() in ctx.view.lower() if a.concept.strip() else False
        return {"assertion_id": a.assertion_id, "label": "supported" if present else "not_established",
                "reason_code": "consistent" if present else "not_found", "route": "lexical"}
    cands = [c for c in retrieve(a.concept, a.category, ctx.sents, k=8) if c.match_type in ("exact", "alias")]
    if not cands:
        return {"assertion_id": a.assertion_id, "label": "not_established", "reason_code": "not_found", "route": "rule"}
    c = cands[0]
    s = ctx.sents[c.sentence_idx]
    ref = infer_context(s.text, *c.span_in_sentence, c.section, a.category)["attrs"]
    if a.category == "medication":
        m = ctx.meds.get(L.med_base(a.concept))
        if m:
            ref["medication_status"], ref["dose"] = m["status"], m["dose"]
    mm = material_mismatches(a.to_dict(), ref, a.category)
    if mm:
        return {"assertion_id": a.assertion_id, "label": "contradicted", "reason_code": REASON_FOR[mm[0]],
                "route": "rule", "pred_attrs": ref}
    return {"assertion_id": a.assertion_id, "label": "supported", "reason_code": "consistent", "route": "rule",
            "pred_attrs": ref}


def _router_accepts(a: Assertion, ctx: NoteContext) -> bool:
    """Selective routing: accept without the LLM only an exact/alias match with no context cue near any
    of its mentions and no rule-detected mismatch."""
    cands = [c for c in retrieve(a.concept, a.category, ctx.sents, k=8) if c.match_type in ("exact", "alias")]
    if not cands:
        return False
    for c in cands:
        s = ctx.sents[c.sentence_idx]
        if any_context_cue(s.text, *c.span_in_sentence, a.category):
            return False
        if c.section in ("family_history", "past_medical_history", "discharge_instructions", "review_of_systems"):
            return False
    r = forward_rule(a, ctx, use_rules=True)
    return r["label"] == "supported"


def _decide(a: Assertion, read: dict) -> tuple[str, str]:
    """Deterministic comparison of asserted attributes with the attributes read from the source."""
    ref = {k: read.get(k) for k in ATTR_KEYS}
    ref["dose"] = read.get("dose", "")
    mm = material_mismatches(a.to_dict(), ref, a.category)
    return ("contradicted", REASON_FOR[mm[0]]) if mm else ("supported", "consistent")


def forward_read(a: Assertion, ctx: NoteContext, llm: LocalLLM, usage: Usage, k: int = 4,
                 no_alignment: bool = False, max_tokens: int = 300) -> dict:
    """Blind mode: the model sees only the concept and passages, never the asserted attributes."""
    ps, mode = _passages_for(a, ctx, k, no_alignment)
    msg = [{"role": "system", "content": READ_SYSTEM},
           {"role": "user", "content": f"Concept: {a.concept}\nCategory: {a.category}\n\nPassages:\n{_fmt_passages(ps)}\n\n{READ_RULES}"}]
    try:
        out = llm.chat_json(msg, READ_SCHEMA, max_tokens=max_tokens, name="concept_reading", usage=usage)
    except LLMError as e:
        return {"assertion_id": a.assertion_id, "label": "ambiguous", "reason_code": "other", "route": "llm_failed",
                "error": str(e), "passage_mode": mode}
    if not out["mentioned"]:
        label, reason = "not_established", "not_found"
    elif out["conflicting"]:
        label, reason = "ambiguous", "conflicting_statements"
    else:
        label, reason = _decide(a, out)
    return {"assertion_id": a.assertion_id, "label": label, "reason_code": reason, "confidence": out["confidence"],
            "route": "llm", "passage_mode": mode,
            "evidence_sentence_idx": [ps[i][0] for i in out["evidence_passages"] if 0 <= i < len(ps)],
            "pred_attrs": {k2: out[k2] for k2 in ATTR_KEYS}}


def forward_llm(a: Assertion, ctx: NoteContext, llm: LocalLLM, usage: Usage, k: int = 4,
                no_alignment: bool = False, max_tokens: int = 300, mode_decision: str = "judge") -> dict:
    if mode_decision == "blind":
        return forward_read(a, ctx, llm, usage, k, no_alignment, max_tokens)
    ps, mode = _passages_for(a, ctx, k, no_alignment)
    msg = [{"role": "system", "content": FWD_SYSTEM},
           {"role": "user", "content": f"Assertion:\n{_assertion_block(a)}\n\nPassages:\n{_fmt_passages(ps)}\n\n{FWD_RULES}"}]
    try:
        out = llm.chat_json(msg, FORWARD_SCHEMA, max_tokens=max_tokens, name="forward_verification", usage=usage)
    except LLMError as e:
        return {"assertion_id": a.assertion_id, "label": "ambiguous", "reason_code": "other", "route": "llm_failed",
                "error": str(e), "passage_mode": mode}
    ev = [ps[i][0] for i in out["evidence_passages"] if 0 <= i < len(ps)]
    if mode_decision == "hybrid" and out["label"] in ("supported", "contradicted"):
        out["label"], out["reason_code"] = _decide(a, out)
    return {"assertion_id": a.assertion_id, "label": out["label"], "reason_code": out["reason_code"],
            "confidence": out["confidence"], "route": "llm", "passage_mode": mode, "evidence_sentence_idx": ev,
            "pred_attrs": {k2: out[k2] for k2 in ATTR_KEYS}}


def forward_llm_batch(items: list[Assertion], ctx: NoteContext, llm: LocalLLM, usage: Usage, k: int = 4,
                      max_tokens: int = 1600) -> list[dict]:
    """Several assertions of ONE note in one call (never mixes notes)."""
    pool, blocks = [], []
    for a in items:
        ps, _ = _passages_for(a, ctx, k, False)
        ids = []
        for p in ps:
            if p not in pool:
                pool.append(p)
            ids.append(pool.index(p))
        blocks.append(_assertion_block(a) + f"\ncandidate passages: {ids}")
    msg = [{"role": "system", "content": FWD_SYSTEM},
           {"role": "user", "content": "Assertions:\n\n" + "\n\n".join(blocks) + f"\n\nPassages:\n{_fmt_passages(pool)}\n\n"
                                       + FWD_RULES + "\nReturn one result per assertion id."}]
    try:
        out = llm.chat_json(msg, FORWARD_BATCH_SCHEMA, max_tokens=max_tokens, name="forward_batch", usage=usage)
        by = {r["assertion_id"]: r for r in out["results"]}
    except LLMError as e:
        by, err = {}, str(e)
    res = []
    for a in items:
        r = by.get(a.assertion_id)
        if r is None:
            res.append({"assertion_id": a.assertion_id, "label": "ambiguous", "reason_code": "other",
                        "route": "llm_batch_missing"})
        else:
            res.append({"assertion_id": a.assertion_id, "label": r["label"], "reason_code": r["reason_code"],
                        "confidence": r["confidence"], "route": "llm_batch",
                        "pred_attrs": {k2: r[k2] for k2 in ATTR_KEYS}})
    return res


def verify_forward(system: str, assertions: list[Assertion], ctx: NoteContext, llm: LocalLLM | None = None,
                   usage: Usage | None = None, k: int = 4, batch_size: int = 0, mode: str = "judge") -> list[dict]:
    usage = usage if usage is not None else Usage()
    if system == "A":
        return [forward_rule(a, ctx, False, strict_lexical=True) for a in assertions]
    if system == "B":
        return [forward_rule(a, ctx, True) for a in assertions]
    if system in ("C", "D"):
        todo = list(assertions)
        done = []
    elif system == "CS":
        done, todo = [], []
        for a in assertions:
            if _router_accepts(a, ctx):
                done.append({"assertion_id": a.assertion_id, "label": "supported", "reason_code": "consistent",
                             "route": "router_accept"})
            else:
                todo.append(a)
    else:
        raise ValueError(system)
    if batch_size and system != "D":
        for i in range(0, len(todo), batch_size):
            done += forward_llm_batch(todo[i:i + batch_size], ctx, llm, usage, k)
    else:
        done += [forward_llm(a, ctx, llm, usage, k, no_alignment=(system == "D"), mode_decision=mode) for a in todo]
    order = {a.assertion_id: i for i, a in enumerate(assertions)}
    return sorted(done, key=lambda r: order[r["assertion_id"]])


# ------------------------------------------------------------------------------ reverse
def _extracted_matches(f: Finding, extracted: list[Assertion], thr: float) -> list[tuple[float, Assertion]]:
    m = [(concept_match(f.concept, a.concept, f.category), a) for a in extracted if a.category == f.category]
    return sorted([x for x in m if x[0] >= thr], key=lambda x: -x[0])


def reverse_rule(f: Finding, extracted: list[Assertion], use_rules: bool) -> dict:
    thr = 0.95 if not use_rules else 0.9
    m = _extracted_matches(f, extracted, thr)
    if not m:
        return {"finding_id": f.finding_id, "label": "missing", "matched": [], "route": "rule"}
    if use_rules:
        ref = dict(f.attrs)
        if f.category == "medication":
            ref["dose"] = f.dose
        bad = [a for _, a in m if material_mismatches(a.to_dict(), ref, f.category)]
        if len(bad) == len(m):
            return {"finding_id": f.finding_id, "label": "covered_incorrect_context",
                    "matched": [a.assertion_id for a in bad], "route": "rule"}
    return {"finding_id": f.finding_id, "label": "covered_correctly", "matched": [m[0][1].assertion_id],
            "route": "rule" if use_rules else "lexical"}


def _finding_passage(f: Finding, ctx: NoteContext) -> str:
    if f.sentence_idx is not None and 0 <= f.sentence_idx < len(ctx.sents):
        idx = f.sentence_idx
        prev = ctx.sents[idx - 1].text + " / " if idx > 0 else ""
        return (prev + ctx.sents[idx].text)[-500:]
    return ctx.view[max(0, f.start - 200):f.end + 200]


def reverse_llm(f: Finding, extracted: list[Assertion], ctx: NoteContext, llm: LocalLLM, usage: Usage,
                max_list: int = 10) -> dict:
    same = [a for a in extracted if a.category == f.category]
    same.sort(key=lambda a: -concept_match(f.concept, a.concept, f.category))
    same = same[:max_list]
    finding = f"category: {f.category}\nconcept: {f.concept}"
    if f.category == "medication":
        finding += f"\nlisted status from medication lists: {f.attrs.get('medication_status')}"
        if f.dose:
            finding += f"\ndose on list: {f.dose}"
    listing = "\n\n".join(_assertion_block(a) for a in same) or "(no extracted assertions in this category)"
    msg = [{"role": "system", "content": REV_SYSTEM},
           {"role": "user", "content": f"Finding id: {f.finding_id}\n{finding}\n\nNote passage (section: {f.section}):\n"
                                       f"{_finding_passage(f, ctx)}\n\nExtracted assertions:\n{listing}\n\n{REV_RULES}"}]
    try:
        out = llm.chat_json(msg, REVERSE_SCHEMA, max_tokens=250, name="reverse_verification", usage=usage)
    except LLMError as e:
        return {"finding_id": f.finding_id, "label": "ambiguous", "matched": [], "route": "llm_failed", "error": str(e)}
    ids = {a.assertion_id for a in same}
    return {"finding_id": f.finding_id, "label": out["label"], "reason_code": out["reason_code"],
            "matched": [x for x in out["matched_assertion_ids"] if x in ids], "confidence": out["confidence"],
            "route": "llm"}


def reverse_read(f: Finding, extracted: list[Assertion], ctx: NoteContext, llm: LocalLLM, usage: Usage,
                 max_list: int = 12) -> dict:
    """Blind mode: the model sees the finding passage and extracted concept NAMES only; matching is by the model,
    the context comparison is deterministic."""
    same = [a for a in extracted if a.category == f.category]
    same.sort(key=lambda a: -concept_match(f.concept, a.concept, f.category))
    same = same[:max_list]
    listing = "\n".join(f"{a.assertion_id}: {a.concept}" for a in same) or "(none)"
    msg = [{"role": "system", "content": REV_READ_SYSTEM},
           {"role": "user", "content": f"Finding ({f.category}): {f.concept}\nPassage (section: {f.section}):\n"
                                       f"{_finding_passage(f, ctx)}\n\nExtracted {f.category} concepts:\n{listing}\n\n{REV_READ_RULES}"}]
    try:
        out = llm.chat_json(msg, REVERSE_READ_SCHEMA, max_tokens=250, name="finding_reading", usage=usage)
    except LLMError as e:
        return {"finding_id": f.finding_id, "label": "ambiguous", "matched": [], "route": "llm_failed", "error": str(e)}
    ids = {a.assertion_id: a for a in same}
    matched = [ids[x] for x in out["matched_assertion_ids"] if x in ids]
    if not out["stated_for_patient"]:
        label = "out_of_scope"
    elif not matched:
        label = "missing"
    else:
        ref = {k: out[k] for k in ATTR_KEYS}
        ref["dose"] = out.get("dose", "")
        if f.category == "medication" and ref["medication_status"] == "unknown":
            ref["medication_status"] = f.attrs.get("medication_status", "unknown")
        ok = [a for a in matched if not material_mismatches(a.to_dict(), ref, f.category)]
        label = "covered_correctly" if ok else "covered_incorrect_context"
    return {"finding_id": f.finding_id, "label": label, "matched": [a.assertion_id for a in matched],
            "confidence": out["confidence"], "route": "llm"}


COMBO_EXTRA = """Also report what the NOTE PASSAGE itself states about the finding (not what the extraction says):
polarity present | absent | uncertain | unknown; temporality current | historical | resolved | future | unknown;
certainty (diagnoses) confirmed | suspected | ruled_out | unknown, otherwise not_applicable; experiencer patient | family | other | unknown;
medication_status (medications) started | continued | changed | stopped | held | home | unknown, otherwise not_applicable; dose as stated or ""."""


def reverse_combo(f: Finding, extracted: list[Assertion], ctx: NoteContext, llm: LocalLLM, usage: Usage,
                  max_list: int = 10) -> dict:
    """Combo mode: the model decides coverage (missing / covered / out of scope) and reads the finding's context
    from the passage; whether a covered finding has the correct context is decided deterministically."""
    same = [a for a in extracted if a.category == f.category]
    same.sort(key=lambda a: -concept_match(f.concept, a.concept, f.category))
    same = same[:max_list]
    finding = f"category: {f.category}\nconcept: {f.concept}"
    listing = "\n\n".join(_assertion_block(a) for a in same) or "(no extracted assertions in this category)"
    msg = [{"role": "system", "content": REV_SYSTEM},
           {"role": "user", "content": f"Finding id: {f.finding_id}\n{finding}\n\nNote passage (section: {f.section}):\n"
                                       f"{_finding_passage(f, ctx)}\n\nExtracted assertions:\n{listing}\n\n{REV_RULES}\n{COMBO_EXTRA}"}]
    try:
        out = llm.chat_json(msg, REVERSE_COMBO_SCHEMA, max_tokens=300, name="reverse_combo", usage=usage)
    except LLMError as e:
        return {"finding_id": f.finding_id, "label": "ambiguous", "matched": [], "route": "llm_failed", "error": str(e)}
    ids = {a.assertion_id: a for a in same}
    matched = [ids[x] for x in out["matched_assertion_ids"] if x in ids]
    label = out["label"]
    if label in ("covered_correctly", "covered_incorrect_context"):
        if not matched:
            label = "missing"
        else:
            ref = {k: out[k] for k in ATTR_KEYS}
            ref["dose"] = out.get("dose", "")
            if f.category == "medication" and ref["medication_status"] == "unknown":
                ref["medication_status"] = f.attrs.get("medication_status", "unknown")
            ok = [a for a in matched if not material_mismatches(a.to_dict(), ref, f.category)]
            label = "covered_correctly" if ok else "covered_incorrect_context"
    return {"finding_id": f.finding_id, "label": label, "reason_code": out["reason_code"],
            "matched": [a.assertion_id for a in matched], "confidence": out["confidence"], "route": "llm"}


def verify_reverse(system: str, findings: list[Finding], extracted: list[Assertion], ctx: NoteContext,
                   llm: LocalLLM | None = None, usage: Usage | None = None, mode: str = "judge") -> list[dict]:
    rv = {"blind": reverse_read, "combo": reverse_combo}.get(mode, reverse_llm)
    usage = usage if usage is not None else Usage()
    out = []
    for f in findings:
        if system == "A":
            out.append(reverse_rule(f, extracted, use_rules=False))
        elif system == "B":
            out.append(reverse_rule(f, extracted, use_rules=True))
        elif system in ("C", "D"):
            out.append(rv(f, extracted, ctx, llm, usage))
        elif system == "CS":
            r = reverse_rule(f, extracted, use_rules=True)
            if r["label"] == "covered_correctly" and not f.cues:
                r["route"] = "router_accept"
                out.append(r)
            else:
                out.append(rv(f, extracted, ctx, llm, usage))
        else:
            raise ValueError(system)
    return out


# ------------------------------------------------------------------------------ driver
def run_note(system: str, note_id: str, view: str, extracted: list[Assertion], findings: list[Finding],
             llm: LocalLLM | None, directions=("forward", "reverse"), k: int = 4, batch_size: int = 0,
             mode: str = "judge", rmode: str | None = None) -> dict:
    """Verify one note; returns predictions plus cost accounting (no text)."""
    t0 = time.time()
    ctx = NoteContext.build(note_id, view)
    t_align = time.time() - t0
    u = Usage()
    t1 = time.time()
    fwd = verify_forward(system, extracted, ctx, llm, u, k, batch_size, mode) if "forward" in directions else []
    t2 = time.time()
    rev = verify_reverse(system, findings, extracted, ctx, llm, u, rmode or mode) if "reverse" in directions else []
    t3 = time.time()
    return {"note_id": note_id, "system": system, "mode": mode, "rmode": rmode or mode, "forward": fwd, "reverse": rev,
            "cost": {"prep_s": round(t_align, 4), "forward_s": round(t2 - t1, 4), "reverse_s": round(t3 - t2, 4),
                     "llm_calls": u.calls, "llm_failures": u.failures, "llm_retries": u.retries,
                     "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                     "llm_latency_s": u.latency_s}}


def run_many(system, items, llm, workers: int = 16, **kw) -> list[dict]:
    """items: iterable of (note_id, view, extracted, findings). Notes run concurrently; each prompt stays
    within one note."""
    if system in ("A", "B") or llm is None:
        return [run_note(system, *it, llm=None, **kw) for it in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda it: run_note(system, *it, llm=llm, **kw), items))
