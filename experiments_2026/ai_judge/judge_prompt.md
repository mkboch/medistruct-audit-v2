# Review task: is this extracted statement supported by the note?

**Purpose.** A computer system read hospital discharge summaries and wrote down short clinical statements ("assertions"), such as *"chest pain, present, current, in the patient"*. We want to know whether each statement is correct according to the part of the note it came from. You will see one assertion and a few passages taken from that note.

**The single question:**

> **Is this assertion, with all of its attributes, supported by the passages?**

Judge **only from the passages shown**. Do not look anything up, and do not use outside knowledge of the patient. If an attribute is wrong, the assertion as a whole is not supported.

## What the fields mean

| Field | Meaning |
|---|---|
| category | symptom, diagnosis or medication |
| concept | the finding, condition or drug |
| polarity | present, absent (explicitly denied or negative), uncertain, or unknown |
| temporality | current (this admission), historical (past), resolved, future (planned), or unknown |
| certainty | confirmed, suspected (possible, likely, rule-out), ruled out, or unknown |
| experiencer | patient, family (e.g. family history), other person, or unknown |
| medication status | for medications only: started, continued, stopped, held, changed, home medication, discharge medication, etc. |
| dose | for medications only, if stated |
| passages | the note passages for this assertion, separated by blank lines; each starts with the note section it came from |

An **empty field** means the attribute was not recorded or does not apply (for example, medication status for a symptom). Do not count an empty field as an error.

## How to answer

**verdict** (choose one):
- **Supported**: the passages state this concept, and every filled-in attribute agrees with them.
- **Contradicted**: the passages mention the concept, but they disagree with the assertion (for example, the passage says the symptom was denied, or the drug was stopped, not continued).
- **Not in passages**: the passages shown do not mention this concept at all.
- **Unclear**: the passages are genuinely ambiguous or conflicting, so a careful clinician could not decide.

**wrong_attribute** (only if the verdict is Contradicted): the main attribute that is wrong: concept, polarity, temporality, certainty, experiencer, medication status or dose. Otherwise **n/a**.

**rationale**: one sentence explaining the verdict.

## Three examples (invented text, not from real notes)

1. *Assertion:* symptom, **nausea**, present, current, patient. *Passage:* "(section: history of present illness) She reports two days of nausea and vomiting." **verdict: Supported. wrong_attribute: n/a.**
2. *Assertion:* symptom, **fever**, present, current, patient. *Passage:* "(section: review of systems) Denies fever or chills." **verdict: Contradicted. wrong_attribute: polarity** (the fever was denied).
3. *Assertion:* medication, **lisinopril**, continued, 10 mg. *Passages:* "(section: discharge medications) 1. Metoprolol 25 mg PO BID" and "(section: hospital course) Blood pressure was well controlled." **verdict: Not in passages. wrong_attribute: n/a.**

## Output format

Reply with a single JSON object and nothing else:

{"verdict": "Supported|Contradicted|Not in passages|Unclear", "wrong_attribute": "concept|polarity|temporality|certainty|experiencer|medication status|dose|n/a", "rationale": "<one sentence>"}
