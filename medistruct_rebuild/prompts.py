"""Pinned prompt templates. Their SHA-256 hashes are recorded in every receipt and run manifest."""
from __future__ import annotations

import hashlib

EXTRACT_SYSTEM = ("You extract clinical information from a hospital discharge summary into structured assertions. "
                  "Use only information stated in the note. Answer with JSON only.")

EXTRACT_USER = """Extract assertions about the patient's symptoms, diagnoses and medications from the note below.

For each assertion give:
- category: symptom | diagnosis | medication
- concept: a short clinical term as written in the note (for example "shortness of breath", "atrial fibrillation", "metoprolol tartrate")
- polarity: present | absent (denied or negated) | uncertain | unknown
- temporality: current | historical (past history) | resolved | future (conditional, instructions, risks) | unknown
- certainty: for diagnoses confirmed | suspected | ruled_out | unknown; for symptoms and medications not_applicable
- experiencer: patient | family | other | unknown
- medication_status: for medications started | continued | stopped | held | changed | home | discharge | active | unknown; otherwise not_applicable
- dose, route, frequency: for medications as stated (empty strings if not stated or not a medication)
- evidence_quote: an exact quote of at most 20 words copied from the note that states this assertion

Include denied symptoms, suspected and ruled-out diagnoses, past medical history, family history, and medications that were stopped or held, each with the attributes that the note supports. List each concept once per distinct clinical meaning. Also write a 2-4 sentence assessment_summary of the hospitalisation.

NOTE:
<<<
{note}
>>>"""

REGEN_SYSTEM = "You write concise clinical discharge summaries from structured data. Use only the facts given."
REGEN_USER = """Write a discharge summary in plain text from the structured assertions below. Use the section headers Chief Complaint, History of Present Illness, Past Medical History, Family History, Brief Hospital Course, Medications on Admission, Discharge Medications, Discharge Diagnosis and Discharge Instructions, each followed by a colon on its own line. Express every assertion with its clinical meaning (negation, uncertainty, timing, experiencer, medication status and dose). Do not add facts.

STRUCTURED ASSERTIONS (JSON):
{structured}"""


def sha(*parts: str) -> str:
    return hashlib.sha256("\x1e".join(parts).encode("utf-8")).hexdigest()


EXTRACT_PROMPT_SHA = sha(EXTRACT_SYSTEM, EXTRACT_USER)
REGEN_PROMPT_SHA = sha(REGEN_SYSTEM, REGEN_USER)
