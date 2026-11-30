"""Clinical lexical resources: abbreviations, a general symptom lexicon, context cues and medication
normalisation. Written for this project from general clinical vocabulary (not derived from any
patient record). The synthetic generator uses its own separate vocabulary (synthetic.py)."""
from __future__ import annotations

import re

ABBREVIATIONS = {
    "sob": "shortness of breath", "doe": "dyspnea on exertion", "cp": "chest pain", "n/v": "nausea and vomiting",
    "abd pain": "abdominal pain", "ha": "headache", "loc": "loss of consciousness", "ams": "altered mental status",
    "le edema": "lower extremity edema", "brbpr": "bright red blood per rectum", "htn": "hypertension",
    "hld": "hyperlipidemia", "dm": "diabetes mellitus", "dm2": "type 2 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus", "chf": "congestive heart failure", "hf": "heart failure",
    "hfref": "heart failure with reduced ejection fraction", "afib": "atrial fibrillation",
    "a-fib": "atrial fibrillation", "af": "atrial fibrillation", "cad": "coronary artery disease",
    "mi": "myocardial infarction", "nstemi": "non-st elevation myocardial infarction",
    "copd": "chronic obstructive pulmonary disease", "ckd": "chronic kidney disease", "aki": "acute kidney injury",
    "uti": "urinary tract infection", "pna": "pneumonia", "pe": "pulmonary embolism", "dvt": "deep vein thrombosis",
    "cva": "stroke", "tia": "transient ischemic attack", "gerd": "gastroesophageal reflux disease",
    "gib": "gastrointestinal bleed", "gi bleed": "gastrointestinal bleed", "osa": "obstructive sleep apnea",
    "bph": "benign prostatic hyperplasia", "esrd": "end stage renal disease", "hcv": "hepatitis c",
    "etoh": "alcohol", "s/p": "status post", "h/o": "history of", "r/o": "rule out", "c/o": "complains of",
}

SYMPTOM_LEXICON = sorted(set("""
chest pain|chest discomfort|chest pressure|shortness of breath|dyspnea|dyspnea on exertion|orthopnea|
cough|productive cough|hemoptysis|wheezing|fever|fevers|chills|rigors|night sweats|fatigue|malaise|weakness|
generalized weakness|dizziness|lightheadedness|vertigo|syncope|presyncope|palpitations|headache|
confusion|altered mental status|seizure|numbness|tingling|slurred speech|vision changes|
nausea|vomiting|emesis|abdominal pain|epigastric pain|diarrhea|constipation|melena|hematochezia|
bright red blood per rectum|hematemesis|dysphagia|odynophagia|heartburn|bloating|anorexia|
decreased appetite|weight loss|weight gain|jaundice|dysuria|hematuria|urinary frequency|urinary urgency|
urinary retention|flank pain|back pain|neck pain|joint pain|leg pain|leg swelling|lower extremity edema|
edema|swelling|rash|pruritus|itching|wound drainage|bleeding|bruising|anxiety|depressed mood|insomnia|
falls|fall|sore throat|rhinorrhea|nasal congestion|ear pain|loss of consciousness|pain
""".replace("\n", "").split("|")) - {""})

NEGATION_PRE = ["no", "not", "denies", "denied", "deny", "without", "negative for", "free of", "absence of",
                "no evidence of", "no signs of", "no symptoms of", "never had", "resolved", "rules out",
                "ruled out", "r/o", "unremarkable for", "did not have", "does not have", "no further"]
NEGATION_POST = ["was ruled out", "were ruled out", "ruled out", "is absent", "was absent", "were absent",
                 "was negative", "were negative", "denied", "resolved", "has resolved"]
UNCERTAIN_PRE = ["possible", "possibly", "probable", "probably", "likely", "suspected", "suspect", "suspicion for",
                 "concern for", "concerning for", "cannot exclude", "cannot rule out", "questionable", "query",
                 "rule out", "differential includes", "may have", "might have", "consistent with possible",
                 "worrisome for", "suggestive of"]
UNCERTAIN_POST = ["is suspected", "was suspected", "is possible", "is likely", "was considered", "not excluded",
                  "workup pending", "pending workup"]
HISTORICAL_PRE = ["history of", "h/o", "hx of", "prior", "previous", "previously", "past", "remote",
                  "s/p", "status post", "in the past", "years ago", "childhood"]
RESOLVED_PRE = ["resolved", "no longer", "history of resolved"]
RESOLVED_POST = ["resolved", "has resolved", "now resolved", "since resolved", "no longer present"]
FAMILY_PRE = ["family history", "family history of", "fhx", "mother", "father", "brother", "sister",
              "son", "daughter", "grandmother", "grandfather", "aunt", "uncle", "sibling", "maternal", "paternal"]
FUTURE_PRE = ["if", "should", "return if", "call if", "plan to", "will start", "to start", "consider",
              "monitor for", "watch for", "risk of", "in case of", "prevent", "prophylaxis against"]
MED_START = ["started", "start", "initiated", "begun", "began", "new", "newly", "added", "prescribed"]
MED_STOP = ["stopped", "stop", "discontinued", "discontinue", "d/c'd", "dc'd", "d/c", "ceased", "no longer taking",
            "removed"]
MED_HOLD = ["held", "hold", "holding", "on hold", "paused", "withheld"]
MED_CHANGE = ["increased", "increase", "decreased", "decrease", "reduced", "titrated", "changed", "adjusted",
              "uptitrated", "downtitrated"]
MED_CONTINUE = ["continued", "continue", "resumed", "resume", "unchanged"]
CLAUSE_BREAKS = re.compile(r"\b(but|however|although|though|except|which|who|aside from)\b|[;:]")

MED_STOPWORDS = set("""po iv im sc sq pr sl inh qd daily bid tid qid qhs qam qpm qod q4h q6h q8h q12h prn
tablet tab tabs capsule cap caps patch inhaler neb nebulizer spray solution suspension injection drops
mg mcg g gram grams ml l unit units meq % puff puffs extended release er xl sr dr hcl sodium
once twice three times a day at bedtime nightly morning evening every hours hour as needed for take by mouth
mouth oral orally subcutaneous subcutaneously intravenous intravenously""".split())


def norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9/%\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def expand(s: str) -> str:
    """Normalise and expand whole-token abbreviations."""
    n = norm(s)
    if n in ABBREVIATIONS:
        return ABBREVIATIONS[n]
    return " ".join(ABBREVIATIONS.get(t, t) for t in n.split())


def med_base(s: str) -> str:
    """Medication base name: tokens before the first dose/route/frequency token, at most two tokens."""
    toks = []
    for t in norm(s).split():
        if re.fullmatch(r"[\d.,/]+", t) or re.fullmatch(r"[\d.]+(mg|mcg|g|ml|units?)", t) or t in MED_STOPWORDS:
            if toks:
                break
            continue
        toks.append(t)
        if len(toks) == 2:
            break
    return " ".join(toks)


def content_tokens(s: str) -> set[str]:
    stop = {"of", "the", "a", "an", "and", "or", "with", "to", "in", "on", "for", "at", "by", "is", "was"}
    return {t for t in expand(s).split() if t not in stop and len(t) > 1}


def tokens_match(phrase: str, text: str) -> list[tuple[int, int]]:
    """All whole-word, case-insensitive occurrences of phrase in text (offsets in text)."""
    p = (phrase or "").strip()
    if not p:
        return []
    pat = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(t) for t in p.split()) + r"(?![A-Za-z0-9])"
    return [(m.start(), m.end()) for m in re.finditer(pat, text, re.IGNORECASE)]
