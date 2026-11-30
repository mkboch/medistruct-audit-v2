"""Synthetic semantic challenge set: fictional discharge summaries with assertion-level ground truth,
and controlled extraction errors injected into the *structured* side only (the note stays consistent).

Everything here is invented for this project. No text is derived from any patient record.

Contamination controls
- vocabulary and phrasing templates are split into disjoint dev and test families;
- injected errors change structured attributes, not note wording, so the same note sentence can
  support one assertion and contradict another (the verifier must read context);
- `shortcut_balance` checks that attribute values alone do not predict the label.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .schema import Assertion

# ------------------------------------------------------------------------------- vocabulary
SYMPTOMS = [("chest pain", ["chest discomfort"]), ("shortness of breath", ["dyspnea", "SOB"]), ("nausea", []),
            ("vomiting", ["emesis"]), ("abdominal pain", ["abd pain"]), ("headache", ["head pain"]),
            ("fever", ["febrile episodes"]), ("cough", []), ("dizziness", ["lightheadedness"]), ("palpitations", []),
            ("fatigue", ["tiredness"]), ("diarrhea", ["loose stools"]), ("leg swelling", ["lower extremity edema"]),
            ("chills", []), ("back pain", []), ("dysuria", ["painful urination"]), ("syncope", ["fainting"]),
            ("confusion", ["altered mental status"]), ("rash", []), ("weight loss", []), ("hematuria", ["blood in urine"]),
            ("melena", ["black stools"]), ("wheezing", []), ("numbness", []), ("orthopnea", []), ("night sweats", []),
            ("joint pain", ["arthralgia"]), ("constipation", []), ("sore throat", []), ("blurred vision", [])]
DIAGNOSES = [("pneumonia", []), ("congestive heart failure", ["CHF", "heart failure"]),
             ("atrial fibrillation", ["afib"]), ("urinary tract infection", ["UTI"]), ("acute kidney injury", ["AKI"]),
             ("hypertension", ["HTN"]), ("type 2 diabetes mellitus", ["DM2"]),
             ("chronic obstructive pulmonary disease", ["COPD"]), ("pulmonary embolism", ["PE"]),
             ("deep vein thrombosis", ["DVT"]), ("cellulitis", []), ("gastrointestinal bleed", ["GI bleed"]),
             ("myocardial infarction", ["MI"]), ("stroke", ["CVA"]), ("sepsis", []), ("pancreatitis", []),
             ("asthma", []), ("hypothyroidism", []), ("anemia", []), ("chronic kidney disease", ["CKD"]),
             ("coronary artery disease", ["CAD"]), ("cholecystitis", []), ("diverticulitis", []),
             ("hyperlipidemia", ["HLD"]), ("osteoarthritis", []), ("gout", []), ("cirrhosis", []),
             ("breast cancer", []), ("colon cancer", []), ("migraine", []), ("depression", []),
             ("obstructive sleep apnea", ["OSA"])]
MEDS = [("lisinopril", ["10 mg", "20 mg"], "PO", "daily"), ("metoprolol tartrate", ["25 mg", "50 mg"], "PO", "BID"),
        ("furosemide", ["20 mg", "40 mg"], "PO", "daily"), ("atorvastatin", ["40 mg", "80 mg"], "PO", "at bedtime"),
        ("metformin", ["500 mg", "1000 mg"], "PO", "BID"), ("apixaban", ["5 mg", "2.5 mg"], "PO", "BID"),
        ("warfarin", ["5 mg", "2.5 mg"], "PO", "daily"), ("aspirin", ["81 mg", "325 mg"], "PO", "daily"),
        ("amlodipine", ["5 mg", "10 mg"], "PO", "daily"), ("levothyroxine", ["50 mcg", "75 mcg"], "PO", "daily"),
        ("omeprazole", ["20 mg", "40 mg"], "PO", "daily"), ("insulin glargine", ["10 units", "20 units"], "SC", "at bedtime"),
        ("prednisone", ["40 mg", "20 mg"], "PO", "daily"), ("gabapentin", ["300 mg", "600 mg"], "PO", "TID"),
        ("sertraline", ["50 mg", "100 mg"], "PO", "daily"), ("tamsulosin", ["0.4 mg", "0.8 mg"], "PO", "daily"),
        ("pantoprazole", ["40 mg", "20 mg"], "PO", "daily"), ("hydrochlorothiazide", ["25 mg", "12.5 mg"], "PO", "daily"),
        ("spironolactone", ["25 mg", "50 mg"], "PO", "daily"), ("carvedilol", ["6.25 mg", "12.5 mg"], "PO", "BID"),
        ("clopidogrel", ["75 mg", "150 mg"], "PO", "daily"), ("allopurinol", ["100 mg", "300 mg"], "PO", "daily"),
        ("losartan", ["50 mg", "100 mg"], "PO", "daily"), ("diltiazem", ["120 mg", "180 mg"], "PO", "daily"),
        ("albuterol inhaler", ["2 puffs", "2 puffs"], "INH", "every 4 hours as needed"),
        ("cephalexin", ["500 mg", "250 mg"], "PO", "QID"), ("ciprofloxacin", ["500 mg", "250 mg"], "PO", "BID"),
        ("oxycodone", ["5 mg", "10 mg"], "PO", "every 6 hours as needed"), ("senna", ["8.6 mg", "17.2 mg"], "PO", "at bedtime"),
        ("docusate", ["100 mg", "200 mg"], "PO", "BID")]
REASONS = ["low blood pressure", "worsening kidney function", "bleeding risk", "a slow heart rate",
           "a high potassium level", "a fall at home"]  # deliberately not vocabulary concepts


def split_vocab(items: list, split: str) -> list:
    """Disjoint vocabulary: dev uses indices with i % 5 in {0, 1}; test uses the rest."""
    keep = {"dev": (0, 1), "test": (2, 3, 4), "confirm": (2, 3, 4)}[split]
    return [x for i, x in enumerate(items) if i % 5 in keep]


# ------------------------------------------------------------------------------- templates
# family 0/1 -> dev, family 2/3 -> test. {c}=concept, {C}=capitalised concept, {P}=pronoun
# Families 0/1 (dev) were available while the deterministic rules (rules-v1) were written.
# Families 2/3 (test) were written AFTER rules-v1 was frozen, deliberately using natural constructions
# outside the rule cue lexicon (pseudo-negation, distant cues, unlisted status verbs), so that test
# results measure generalisation rather than template matching.
# Families 4/5 (confirm) were written on 2026-11-29, after the test results had been seen but before any
# confirmation-split run, as an independent confirmation set (plain and indirect phrasings mixed); nothing
# was tuned on confirmation results (see docs/rebuild_2026/SYNTHETIC_AUDIT.md).
T = {
    "sx_present": [["{P} presented with {c}.", "{P} reports {c} for the past several days."],
                   ["Chief concern was {c}.", "{P} endorses {c} since yesterday."],
                   ["Unfortunately the {c} persisted throughout the stay.", "There was no improvement in {c} despite treatment.",
                    "{P} continues to struggle with {c}."],
                   ["The {c} has not resolved.", "{P} was bothered by {c} on most days.", "Main issue on arrival was {c}."],
                 ["{P} came in because of {c}.", "Since last week {P_l} has had {c}."],
                   ["{C} was the reason for presentation.", "{P} notes {c} that worsens with activity."]],
    "sx_absent": [["{P} denies {c}.", "No {c}."],
                  ["Negative for {c}.", "{P} reports no {c}."],
                  ["{P} has not experienced any {c}.", "Review of systems was otherwise negative, including for {c}."],
                  ["{C}: none reported.", "{P} was asked specifically about {c} and said that did not occur."],
                ["{P} reports that {c} has not been a problem.", "No complaints of {c}."],
                  ["{C} was specifically denied.", "Negative review for {c}."]],
    "sx_future": [["Please return if you develop {c}."], ["Call your doctor if you have {c}."],
                  ["Watch closely for any new {c} at home."], ["New {c} after discharge would warrant reassessment."],
                ["If {c} develops, come back to the hospital."], ["Report any {c} to your primary care provider."]],
    "dx_current": [["{P} was treated for {c}.", "Admitted with {c}."], ["Management of {c} was continued.", "{C} was diagnosed this admission."],
                   ["Ultimately diagnosed with {c}.", "The course was complicated by {c}."],
                   ["{P} received treatment directed at {c} with improvement.", "Imaging and labs established {c}."],
                 ["Workup confirmed {c}.", "{P} was found to have {c}."],
                   ["Diagnosis this stay: {c}.", "{C} was identified and treated."]],
    "dx_suspected": [["There was concern for {c}; workup is pending at discharge."], ["Possible {c}, to be evaluated as an outpatient."],
                     ["{C} remains on the differential until results return."], ["Presumed {c}; confirmatory testing is outstanding."],
                   ["Probable {c}; follow-up imaging recommended."], ["{C} could not be excluded and remains under consideration."]],
    "dx_ruled_out": [["{C} was ruled out."], ["Workup was negative for {c}."],
                     ["{C} was considered but felt unlikely after testing."], ["The team does not believe this represents {c}."],
                   ["Testing excluded {c}."], ["Initial concern for {c} resolved after a negative workup."]],
    "dx_historical": [["- {c}"], ["- {c}"], ["- {c}, diagnosed many years ago"], ["- {c} (longstanding)"],
                    ["- {c} (history)"], ["- remote {c}"]],
    "dx_resolved": [["- {c}, resolved"], ["- {c}, now resolved"], ["- {c} in childhood, no recurrence since"],
                    ["- {c}, treated and cured years ago"],
                  ["- {c}, in remission"], ["- {c}, no longer active"]],
    "dx_family": [["Mother with {c}."], ["Father had {c}."], ["{C} runs in the family."],
                  ["{P_poss} brother was diagnosed with {c} last year."],
                ["{P_poss} mother was treated for {c}."], ["Paternal history of {c}."]],
    "med_started": [["{N} was started this admission."], ["Started {n} for new therapy."],
                    ["You will now also take {n}."], ["{N} is a new prescription as of this visit."],
                  ["{N} was newly prescribed."], ["Begin taking {n} after discharge."]],
    "med_stopped": [["{N} was discontinued due to {r}."], ["{N} was stopped because of {r}."],
                    ["{N} was not continued at discharge given {r}."], ["{N} should no longer be taken because of {r}."],
                  ["{N} was stopped during the stay because of {r}."], ["Discontinue {n} given {r}."]],
    "med_held": [["{N} was held because of {r} and should not be taken until follow-up."],
                 ["Holding {n} in the setting of {r}."], ["Do not take {n} until your doctor tells you it is safe, given {r}."],
                 ["{N} is paused for now because of {r}; your physician will decide when to restart it."],
               ["Hold {n} until the clinic visit because of {r}."], ["{N} is temporarily on hold given {r}."]],
    "med_changed": [["{N} was increased to {d2}."], ["{N} dose was changed to {d2}."],
                    ["Your {n} dose is now {d2}."], ["Going forward take {n} {d2} instead of your previous amount."],
                  ["{N} reduced to {d2}."], ["New dose of {n}: {d2}."]],
}


def _fam(split: str, rng: random.Random) -> int:
    return {"dev": (0, 1), "test": (2, 3), "confirm": (4, 5)}[split][rng.randrange(2)] if split != "dev" else rng.choice((0, 1))


@dataclass
class SynthNote:
    note_id: str
    split: str
    text: str
    gold: list[Assertion]


class _Builder:
    def __init__(self):
        self.parts: list[str] = []
        self.pos = 0

    def add(self, s: str) -> tuple[int, int]:
        start = self.pos
        self.parts.append(s)
        self.pos += len(s)
        return start, self.pos

    def text(self) -> str:
        return "".join(self.parts)


def make_note(idx: int, split: str, seed: int = 0, long_note: bool = False, contradictory: bool = False) -> SynthNote:
    rng = random.Random(f"{seed}-{split}-{idx}")
    sx, dx, md = split_vocab(SYMPTOMS, split), split_vocab(DIAGNOSES, split), split_vocab(MEDS, split)
    P = rng.choice(["She", "He"])
    rng.shuffle(sx)
    rng.shuffle(dx)
    rng.shuffle(md)
    sx_pos, sx_neg, sx_fut = sx[:rng.randint(2, 3)], sx[3:3 + rng.randint(1, 3)], sx[6:7]
    dxi = iter(dx)
    dx_cur = [next(dxi) for _ in range(rng.randint(1, 2))]
    dx_sus = [next(dxi) for _ in range(rng.randint(0, 1))]
    dx_ro = [next(dxi) for _ in range(rng.randint(0, 1))]
    dx_hist = [next(dxi) for _ in range(rng.randint(1, 2))]
    dx_res = [next(dxi) for _ in range(rng.randint(0, 1))]
    dx_fam = [next(dxi) for _ in range(rng.randint(0, 1))]
    mi = iter(md)
    m_cont = [next(mi) for _ in range(rng.randint(1, 3))]
    m_stop = [next(mi) for _ in range(rng.randint(0, 1))]
    m_held = [next(mi) for _ in range(rng.randint(0, 1))]
    m_chg = [next(mi) for _ in range(rng.randint(0, 1))]
    m_new = [next(mi) for _ in range(rng.randint(1, 2))]

    b, gold, n = _Builder(), [], [0]

    def g(cat, concept, span, **attrs):
        n[0] += 1
        base = {"polarity": "present", "temporality": "current", "experiencer": "patient",
                "certainty": "confirmed" if cat == "diagnosis" else ("not_applicable" if cat == "medication" else "unknown"),
                "medication_status": "not_applicable" if cat != "medication" else "unknown"}
        base.update(attrs)
        gold.append(Assertion(assertion_id=f"G{n[0]}", category=cat, concept=concept, evidence_start=span[0],
                              evidence_end=span[1], origin="gold", **base))

    def tpl(kind, **kw):
        fam = T[kind][_fam(split, rng)]
        t = rng.choice(fam)
        c = kw.get("c", "")
        return t.format(P=P, P_l=P.lower(), P_poss="Her" if P == "She" else "His", c=c, C=c[:1].upper() + c[1:], n=kw.get("n", ""),
                        N=kw.get("n", "")[:1].upper() + kw.get("n", "")[1:], r=kw.get("r", ""), d2=kw.get("d2", ""))

    syn_map = {c: v for c, v in SYMPTOMS + DIAGNOSES}

    def surface(c: str) -> str:
        """Test split only: sometimes write a synonym or abbreviation in the note text."""
        if split in ("test", "confirm") and syn_map.get(c) and rng.random() < 0.25:
            return rng.choice(syn_map[c])
        return c

    def put(sentence: str, concept: str, cat: str, sf: str | None = None, **attrs):
        start, _ = b.add(sentence)
        form = sf or concept
        i = sentence.lower().find(form.lower())
        span = (start + i, start + i + len(form)) if i >= 0 else (start, start + len(sentence))
        g(cat, concept, span, **attrs)
        b.add(" ")

    age = rng.randint(34, 88)
    b.add(f"Name: ___ Unit No: ___\nAdmission Date: ___ Discharge Date: ___\nSex: {'F' if P == 'She' else 'M'}\n"
          f"Service: MEDICINE\nAllergies: No Known Allergies\n\nChief Complaint:\n{sx_pos[0][0]}\n\n")
    b.add(f"History of Present Illness:\nThe patient is a {age} year old with the history below. ")
    for c, _ in sx_pos:
        sc = surface(c)
        put(tpl("sx_present", c=sc), c, "symptom", sf=sc)
    for c, _ in sx_neg:
        sc = surface(c)
        put(tpl("sx_absent", c=sc), c, "symptom", sf=sc, polarity="absent")
    if contradictory and sx_neg:
        c = sx_neg[0][0]
        b.add(f"\n\nReview of Systems:\nPositive for {c}. ")
        gold = [a for a in gold if not (a.concept == c and a.polarity == "absent")]
        g("symptom", c, (b.pos - len(c) - 2, b.pos - 2), polarity="unknown", certainty="unknown")
        gold[-1].origin = "gold_ambiguous"
    b.add("\n\nPast Medical History:\n")
    for c, _ in dx_hist:
        put(tpl("dx_historical", c=c), c, "diagnosis", temporality="historical")
        b.add("\n")
    for c, _ in dx_res:
        put(tpl("dx_resolved", c=c), c, "diagnosis", temporality="resolved")
        b.add("\n")
    b.add("\nFamily History:\n")
    if dx_fam:
        c = dx_fam[0][0]
        put(tpl("dx_family", c=c), c, "diagnosis", experiencer="family", temporality="unknown")
    else:
        b.add("Noncontributory.")
    b.add("\n\nPhysical Exam:\nVitals stable. Lungs clear bilaterally. Regular rate and rhythm. Abdomen soft, nontender.\n\n"
          "Pertinent Results:\nCBC and basic metabolic panel reviewed; see chart.\n")
    if long_note:
        filler = ("Laboratory trend reviewed daily; values within expected ranges for the clinical course. "
                  "Nursing documentation reviewed. Telemetry without events overnight. ")
        b.add(filler * rng.randint(60, 110) + "\n")
    b.add("\nBrief Hospital Course:\n")
    for c, _ in dx_cur:
        sc = surface(c)
        put(tpl("dx_current", c=sc), c, "diagnosis", sf=sc)
    for c, _ in dx_sus:
        sc = surface(c)
        put(tpl("dx_suspected", c=sc), c, "diagnosis", sf=sc, polarity="uncertain", certainty="suspected")
    for c, _ in dx_ro:
        sc = surface(c)
        put(tpl("dx_ruled_out", c=sc), c, "diagnosis", sf=sc, polarity="absent", certainty="ruled_out")
    for name, doses, route, freq in m_stop:
        put(tpl("med_stopped", n=name, r=rng.choice(REASONS)), name, "medication", medication_status="stopped")
        gold[-1].dose, gold[-1].route, gold[-1].frequency = doses[0], route, freq
    for name, doses, route, freq in m_held:
        put(tpl("med_held", n=name, r=rng.choice(REASONS)), name, "medication", medication_status="held")
        gold[-1].dose, gold[-1].route, gold[-1].frequency = doses[0], route, freq
    for name, doses, route, freq in m_chg:
        put(tpl("med_changed", n=name, d2=doses[1]), name, "medication", medication_status="changed")
        gold[-1].dose, gold[-1].route, gold[-1].frequency = doses[1], route, freq
    for name, doses, route, freq in m_new:
        put(tpl("med_started", n=name), name, "medication", medication_status="started")
        gold[-1].dose, gold[-1].route, gold[-1].frequency = doses[0], route, freq

    def medline(i, name, dose, route, freq):
        return f"{i}. {name[:1].upper() + name[1:]} {dose} {route} {freq}\n"

    b.add("\n\nMedications on Admission:\n")
    adm = m_cont + m_stop + m_held + m_chg
    rng.shuffle(adm)
    for i, (name, doses, route, freq) in enumerate(adm, 1):
        b.add(medline(i, name, doses[0], route, freq))
    b.add("\nDischarge Medications:\n")
    dis = [(m, m[1][1] if m in m_chg else m[1][0]) for m in m_cont + m_chg + m_new]
    rng.shuffle(dis)
    for i, ((name, doses, route, freq), dose) in enumerate(dis, 1):
        line = medline(i, name, dose, route, freq)
        start, _ = b.add(line)
        if (name, doses, route, freq) in m_cont:
            g("medication", name, (start + len(f"{i}. "), start + len(f"{i}. ") + len(name)),
              medication_status="continued")
            gold[-1].dose, gold[-1].route, gold[-1].frequency = dose, route, freq
    b.add("\nDischarge Diagnosis:\n")
    for c, _ in dx_cur:
        b.add(f"{c}\n")
    for c, _ in dx_sus:
        b.add(f"possible {c}\n")
    b.add("\nDischarge Instructions:\nYou were admitted to the hospital and treated as described above. ")
    for c, _ in sx_fut:
        put(tpl("sx_future", c=c), c, "symptom", polarity="unknown", temporality="future")
    b.add("\nFollowup Instructions:\n___\n")
    return SynthNote(f"SYN-{split}-{idx:04d}", split, b.text(), gold)


# ----------------------------------------------------------------------------- eligibility
def eligible(a: Assertion) -> bool:
    """Completeness policy: clinically important findings that an extraction must contain.
    Required: affirmed current patient symptoms; confirmed or suspected current patient diagnoses;
    medications on the discharge list and medications stopped or held during the admission.
    Not required (but scored for faithfulness if extracted): denied symptoms, historical/resolved/
    family/ruled-out diagnoses, future or conditional mentions, contradictory (ambiguous) mentions."""
    if a.origin == "gold_ambiguous" or a.experiencer != "patient":
        return False
    if a.category == "symptom":
        return a.polarity == "present" and a.temporality == "current"
    if a.category == "diagnosis":
        return a.temporality == "current" and a.certainty in ("confirmed", "suspected")
    return a.medication_status in ("started", "continued", "changed", "stopped", "held")


# ------------------------------------------------------------------------- error injection
ERROR_TYPES = ("negation_flip", "certainty_flip", "temporality_flip", "experiencer_flip",
               "med_status_flip", "dose_change", "hallucination")


def _perturb(a: Assertion, rng: random.Random) -> tuple[Assertion, str] | None:
    d = a.to_dict()
    d["origin"] = "synthetic_error"
    if a.category == "symptom" and a.polarity == "absent":
        d.update(polarity="present")
        return Assertion.from_dict(d), "negation_flip"
    if a.category == "symptom" and a.temporality == "future":
        d.update(polarity="present", temporality="current")
        return Assertion.from_dict(d), "temporality_flip"
    if a.category == "symptom" and a.polarity == "present":
        d.update(polarity="absent")
        return Assertion.from_dict(d), "negation_flip"
    if a.category == "diagnosis":
        if a.experiencer == "family":
            d.update(experiencer="patient", temporality="current", certainty="confirmed")
            return Assertion.from_dict(d), "experiencer_flip"
        if a.certainty == "ruled_out":
            d.update(polarity="present", certainty="confirmed")
            return Assertion.from_dict(d), "negation_flip"
        if a.certainty == "suspected":
            d.update(polarity="present", certainty="confirmed")
            return Assertion.from_dict(d), "certainty_flip"
        if a.temporality in ("historical", "resolved"):
            d.update(temporality="current")
            return Assertion.from_dict(d), "temporality_flip"
        d.update(temporality="historical")
        return Assertion.from_dict(d), "temporality_flip"
    if a.category == "medication":
        if a.medication_status in ("stopped", "held"):
            d.update(medication_status=rng.choice(["continued", "discharge"]))
            return Assertion.from_dict(d), "med_status_flip"
        if a.medication_status == "changed":
            old = [m for m in MEDS if m[0] == a.concept]
            if old:
                d.update(dose=old[0][1][0])
                return Assertion.from_dict(d), "dose_change"
        d.update(medication_status="stopped")
        return Assertion.from_dict(d), "med_status_flip"
    return None


def make_challenge(note: SynthNote, seed: int = 0, p_perturb: float = 0.4, p_synonym: float = 0.15,
                   p_omit: float = 0.2, n_halluc: tuple[int, int] = (1, 2)):
    """Return (extraction assertions, forward labels, reverse labels) for one note."""
    rng = random.Random(f"challenge-{seed}-{note.note_id}")
    syn = {c: s for c, s in SYMPTOMS + DIAGNOSES}
    used = {a.concept for a in note.gold}
    extracted, fwd, rev = [], [], []
    k = 0
    for a in note.gold:
        is_elig = eligible(a)
        if is_elig and rng.random() < p_omit:
            rev.append({"note_id": note.note_id, "finding_id": a.assertion_id, "label": "missing"})
            continue
        k += 1
        aid = f"E{k}"
        r = rng.random()
        pert = _perturb(a, rng) if r < p_perturb else None
        if a.origin == "gold_ambiguous":
            e = Assertion.from_dict({**a.to_dict(), "assertion_id": aid, "polarity": "present", "origin": "model"})
            fwd.append({"note_id": note.note_id, "assertion_id": aid, "label": "ambiguous", "error_type": "conflict",
                        "gold_id": a.assertion_id})
        elif pert:
            e, et = pert
            e.assertion_id = aid
            fwd.append({"note_id": note.note_id, "assertion_id": aid, "label": "contradicted", "error_type": et,
                        "gold_id": a.assertion_id})
        else:
            e = Assertion.from_dict({**a.to_dict(), "assertion_id": aid, "origin": "model"})
            et = "none"
            if syn.get(a.concept) and rng.random() < p_synonym / max(1e-9, 1 - p_perturb):
                e.concept = rng.choice(syn[a.concept])
                et = "synonym"
            fwd.append({"note_id": note.note_id, "assertion_id": aid, "label": "supported", "error_type": et,
                        "gold_id": a.assertion_id})
        e.evidence_start = e.evidence_end = None
        e.evidence_quote = ""
        extracted.append(e)
        if is_elig:
            rev.append({"note_id": note.note_id, "finding_id": a.assertion_id,
                        "label": "covered_incorrect_context" if pert else "covered_correctly"})
    low = note.text.lower()
    pool = [c for c, _ in split_vocab(SYMPTOMS, note.split) + split_vocab(DIAGNOSES, note.split)
            if c not in used and c.lower() not in low]
    for _ in range(rng.randint(*n_halluc)):
        if not pool:
            break
        c = pool.pop(rng.randrange(len(pool)))
        cat = "symptom" if c in dict(SYMPTOMS) else "diagnosis"
        k += 1
        extracted.append(Assertion(assertion_id=f"E{k}", category=cat, concept=c, polarity="present",
                                   temporality="current", experiencer="patient",
                                   certainty="confirmed" if cat == "diagnosis" else "unknown", origin="model"))
        fwd.append({"note_id": note.note_id, "assertion_id": f"E{k}", "label": "not_established",
                    "error_type": "hallucination", "gold_id": None})
    order = list(range(len(extracted)))
    rng.shuffle(order)
    return [extracted[i] for i in order], fwd, rev


def build_dataset(out_dir: Path, n_dev: int = 40, n_test: int = 120, seed: int = 0,
                  frac_long: float = 0.15, frac_contradictory: float = 0.08, splits=None) -> dict:
    """Write notes, gold, challenge extractions and labels (gold/labels in separate files)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, n in (splits or (("dev", n_dev), ("test", n_test))):
        rng = random.Random(f"ds-{seed}-{split}")
        files = {k: open(out_dir / f"{split}_{k}.jsonl", "w", encoding="utf-8")
                 for k in ("notes", "gold", "extractions", "labels_forward", "labels_reverse")}
        cnt = {"notes": 0, "gold": 0, "extracted": 0, "fwd": {}, "rev": {}}
        for i in range(n):
            note = make_note(i, split, seed, long_note=rng.random() < frac_long,
                             contradictory=rng.random() < frac_contradictory)
            ex, fwd, rev = make_challenge(note, seed)
            files["notes"].write(json.dumps({"note_id": note.note_id, "split": split, "text": note.text}) + "\n")
            files["gold"].write(json.dumps({"note_id": note.note_id, "assertions": [a.to_dict() for a in note.gold],
                                            "eligible": [a.assertion_id for a in note.gold if eligible(a)]}) + "\n")
            files["extractions"].write(json.dumps({"note_id": note.note_id, "assertions": [a.to_dict() for a in ex]}) + "\n")
            for r in fwd:
                files["labels_forward"].write(json.dumps(r) + "\n")
                cnt["fwd"][r["label"]] = cnt["fwd"].get(r["label"], 0) + 1
            for r in rev:
                files["labels_reverse"].write(json.dumps(r) + "\n")
                cnt["rev"][r["label"]] = cnt["rev"].get(r["label"], 0) + 1
            cnt["notes"] += 1
            cnt["gold"] += len(note.gold)
            cnt["extracted"] += len(ex)
        for f in files.values():
            f.close()
        stats[split] = cnt
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def shortcut_balance(extractions: list[dict], labels: list[dict]) -> dict:
    """For each (category, attribute, value) of the extracted side, the share labelled supported.
    Values near 0 or 1 with large support would indicate an attribute-only shortcut."""
    lab = {(r["note_id"], r["assertion_id"]): r["label"] for r in labels}
    tab = {}
    for rec in extractions:
        for a in rec["assertions"]:
            y = lab[(rec["note_id"], a["assertion_id"])]
            for attr in ("polarity", "temporality", "certainty", "experiencer", "medication_status"):
                key = f"{a['category']}|{attr}|{a[attr]}"
                t = tab.setdefault(key, [0, 0])
                t[0] += y == "supported"
                t[1] += 1
    return {k: {"n": v[1], "share_supported": round(v[0] / v[1], 3)} for k, v in sorted(tab.items())}
