"""Independent source-finding inventory for completeness (reverse) verification.

The inventory is built from the note alone, without looking at the extraction under test:
- medications: line-based parsing of admission and discharge medication lists, reconciled with
  status cues in the hospital course (started / stopped / held / changed / continued);
- diagnoses: discharge-diagnosis list lines (current), past-medical-history lines (historical);
- symptoms: general symptom lexicon matched in chief complaint, HPI and review of systems, with
  deterministic context rules.
An optional second pass by an *independent* local model (not the extractor) can add candidates.

Eligibility (required findings) follows `synthetic.eligible`: affirmed current patient symptoms,
confirmed or suspected current diagnoses, discharge-list medications, and medications stopped or
held during the admission.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import lexicon as L
from .rules import dose_value, infer_context, med_status_from_sentence
from .textproc import Sentence, sections, sentences

_LIST_PREFIX = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")
_DX_PREFIX = re.compile(r"^\s*(?:primary|secondary)\s*(?:diagnos[ie]s)?\s*[:\-]\s*", re.IGNORECASE)


@dataclass
class Finding:
    finding_id: str
    category: str
    concept: str
    attrs: dict
    start: int
    end: int
    section: str
    eligible: bool
    source: str                      # rule_med_list | rule_dx_list | rule_pmh | rule_symptom_lexicon | llm_secondary
    dose: str = ""
    sentence_idx: int | None = None
    cues: dict = field(default_factory=dict)


def _list_lines(text: str, sec_key: str, secs) -> list[tuple[int, int, str]]:
    out = []
    for s in secs:
        if s.key != sec_key:
            continue
        body = text[s.start:s.end]
        first_nl = body.find("\n")
        off = s.start + (first_nl + 1 if first_nl >= 0 else len(body))
        for m in re.finditer(r"[^\n]+", text[off:s.end]):
            line = m.group(0)
            if line.strip() and not line.strip().endswith(":"):
                out.append((off + m.start(), off + m.end(), line))
    return out


def _sent_index(sents: list[Sentence], pos: int) -> int | None:
    for s in sents:
        if s.start <= pos < s.end:
            return s.idx
    return None


def medication_inventory(text: str, sents: list[Sentence], secs) -> list[dict]:
    adm, dis = {}, {}
    for key, store in (("medications_on_admission", adm), ("discharge_medications", dis)):
        for s, e, line in _list_lines(text, key, secs):
            clean = _LIST_PREFIX.sub("", line).strip()
            base = L.med_base(clean)
            if base and base not in store:
                lead = len(line) - len(line.lstrip())
                pre = len(_LIST_PREFIX.match(line).group(0)) if _LIST_PREFIX.match(line) else lead
                store[base] = {"start": s + pre, "end": e, "dose": dose_value(clean), "text": clean}
    course_cues = {}
    for snt in sents:
        if snt.section not in ("brief_hospital_course", "assessment_and_plan", "discharge_instructions"):
            continue
        for base in set(adm) | set(dis):
            hits = L.tokens_match(base.split()[0], snt.text)
            if hits:
                st = med_status_from_sentence(snt.text, snt.section)
                if st != "unknown":
                    course_cues.setdefault(base, (st, snt))
    out = []
    for base in list(dict.fromkeys(list(dis) + list(adm))):
        cue = course_cues.get(base, (None, None))[0]
        in_a, in_d = base in adm, base in dis
        if in_d and in_a:
            changed = adm[base]["dose"] and dis[base]["dose"] and adm[base]["dose"] != dis[base]["dose"]
            status = "changed" if (changed or cue == "changed") else "continued"
        elif in_d:
            status = "started"
        else:
            status = "held" if cue == "held" else "stopped"
        loc = dis.get(base) or adm.get(base)
        snt = course_cues.get(base, (None, None))[1]
        if status in ("stopped", "held", "started") and snt is not None:
            hit = L.tokens_match(base.split()[0], snt.text)[0]
            start, end = snt.start + hit[0], snt.start + hit[1]
        else:
            start, end = loc["start"], loc["end"]
        out.append({"concept": base, "status": status, "start": start, "end": end,
                    "dose": (dis.get(base) or adm.get(base))["dose"]})
    return out


def build_inventory(view: str) -> list[Finding]:
    secs = sections(view)
    sents = sentences(view)
    out: list[Finding] = []
    seen = set()

    def add(f: Finding):
        key = (f.category, L.expand(f.concept) if f.category != "medication" else L.med_base(f.concept))
        if key in seen:
            return
        seen.add(key)
        out.append(f)

    for m in medication_inventory(view, sents, secs):
        attrs = {"polarity": "present", "temporality": "current", "experiencer": "patient",
                 "certainty": "not_applicable", "medication_status": m["status"]}
        add(Finding(f"F{len(out) + 1}", "medication", m["concept"], attrs, m["start"], m["end"],
                    "discharge_medications" if m["status"] in ("started", "continued", "changed") else "medications_on_admission",
                    True, "rule_med_list", m["dose"], _sent_index(sents, m["start"])))
    for key, temporal, src in (("discharge_diagnoses", "current", "rule_dx_list"),
                               ("past_medical_history", "historical", "rule_pmh")):
        for s, e, line in _list_lines(view, key, secs):
            clean = _DX_PREFIX.sub("", _LIST_PREFIX.sub("", line)).strip().rstrip(".")
            if not clean or len(clean) > 100:
                continue
            for part in re.split(r"\s*[;,]\s*(?![^()]*\))", clean)[:3]:
                part = part.strip()
                if not part or len(part) < 3:
                    continue
                rel = line.find(part)
                ctx = infer_context(line, max(rel, 0), max(rel, 0) + len(part), key, "diagnosis")
                attrs = ctx["attrs"]
                # strip leading uncertainty words from the concept itself
                concept = re.sub(r"^(possible|probable|likely|suspected|prior|history of)\s+", "", part, flags=re.I)
                concept = re.sub(r"\s*\(?(now |since )?resolved\)?$", "", concept, flags=re.I).strip()
                if temporal == "historical" and attrs["temporality"] == "current":
                    attrs["temporality"] = "historical"
                elig = (attrs["temporality"] == "current" and attrs["experiencer"] == "patient"
                        and attrs["certainty"] in ("confirmed", "suspected"))
                add(Finding(f"F{len(out) + 1}", "diagnosis", concept, attrs, s + max(rel, 0),
                            s + max(rel, 0) + len(part), key, elig, src, "", _sent_index(sents, s), ctx["cues"]))
    for snt in sents:
        if snt.section not in ("chief_complaint", "history_of_present_illness", "review_of_systems"):
            continue
        low = snt.text.lower()
        taken: list[tuple[int, int]] = []
        for term in sorted(L.SYMPTOM_LEXICON, key=len, reverse=True):
            if term not in low:
                continue
            for a, b in L.tokens_match(term, snt.text):
                if any(a < y and b > x for x, y in taken):
                    continue
                taken.append((a, b))
                ctx = infer_context(snt.text, a, b, snt.section, "symptom")
                attrs = ctx["attrs"]
                elig = attrs["polarity"] == "present" and attrs["temporality"] == "current" and attrs["experiencer"] == "patient"
                add(Finding(f"F{len(out) + 1}", "symptom", snt.text[a:b], attrs, snt.start + a, snt.start + b,
                            snt.section, elig, "rule_symptom_lexicon", "", snt.idx, ctx["cues"]))
    return out
