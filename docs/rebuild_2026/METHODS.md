# Methods: Bidirectional Clinical Semantic Verification (BCSV) rebuild

This document describes the method and evaluation as implemented in `medistruct_rebuild/`. Numerical results are
reported only in `FINAL_EXECUTION_REPORT.md` and the machine-readable files under `experiments_2026/`.

## 1. Clinical assertion representation (`schema.py`)
Each extracted item is an assertion with:
- `category` (symptom, diagnosis, medication) and `concept`;
- `polarity` (present, absent, uncertain, unknown);
- `temporality` (current, historical, resolved, future, unknown);
- `certainty` for diagnoses (confirmed, suspected, ruled_out, unknown);
- `experiencer` (patient, family, other, unknown);
- `medication_status` (started, continued, stopped, held, changed, home, discharge, active, unknown);
- `dose`, `route`, `frequency`;
- the source section and evidence offsets.

Out-of-vocabulary model values become `unknown`, never a guessed status. Diagnosis "historical" is expressed through `temporality`, not `certainty`.

**Legacy strings.** The historical schema stored plain strings, so a string means "mentioned" only. `legacy_to_assertions` sets every clinical attribute to `unknown`, and scoring treats `unknown` as "not asserted".

For comparison with string-level references, assertions are projected back to string lists under two documented policies:
- `mention`: every concept;
- `affirmed`: patient, not negated, not ruled out, current or unknown time, and medications not stopped or held.

**Medication status at discharge.** It is compared on a coarse state:
- on at discharge: started, continued, changed, discharge, active;
- off at discharge: stopped, held.

`home` (admission list only) and `unknown` have no coarse state.

**Dose.** A dose mismatch counts only when both doses are stated. Doses are compared as numbers:
- thousands separators are accepted ("1,000 mg" = 1000 mg);
- gram and microgram amounts are converted to milligrams ("1 g" = "1000 mg", "500 mcg" = "0.5 mg");
- other units (unit, ml, meq) are compared as written.

The same comparison decides whether a medication's dose changed between the admission and discharge lists in the source-finding inventory. This corrects an earlier parser that read "1,000 mg" as "0 mg" and treated equivalent mass units as different; `experiments_2026/dose_correction/` documents its effect on the reported results.

## 2. Text provenance (`textproc.py`, `extraction.py`)
Three texts are kept distinct:
- **source:** the stored note;
- **view:** the whitespace-normalised full note in original order, with head/tail truncation only above 60,000 characters;
- **model-visible text:** the view of each attempt, saved verbatim with its SHA-256.

The model returns a short evidence quote, which is located in the view of the attempt whose output was selected. Offsets therefore always refer to text the model actually saw.

**Attempts.** Up to three attempts are made:
1. 60k-character view, 9,000 output tokens;
2. 60k-character view, 14,000 output tokens;
3. 30k-character view, 12,000 output tokens.

The same plan is used for every note (`restricted.py --attempt-plan` default). An earlier real-note run (R1) whose budget was raised part-way through is superseded; its aggregates are kept in `experiments_2026/aggregate_results/mimic_R1_superseded/` and are not reported. Every attempt is recorded. Failed notes are retried on resume and counted, never dropped.

## 3. BCSV method (`alignment.py`, `rules.py`, `inventory.py`, `verifier.py`)
**Stage 1: lexical alignment.** Exact, abbreviation-alias and token-overlap retrieval returns at most k=4 candidate passages, each with its section and one preceding line of context. If nothing is retrieved, up to 24 sentences from category-relevant sections are used instead. A lexical match is only a candidate; it never implies support.

**Forward verification (faithfulness).** For each extracted assertion:
- the local verifier reads the candidate passages and reports, without seeing the asserted attributes ("blind" mode), whether the concept is mentioned, whether statements conflict, and the polarity, temporality, certainty, experiencer, medication status and dose stated in the source;
- a deterministic comparison (`rules.material_mismatches`) labels the assertion:
  - **supported:** no material mismatch;
  - **contradicted:** a material mismatch, with a reason code;
  - **not_established:** the concept is not mentioned;
  - **ambiguous:** conflicting statements, **or** a verifier call that returned no valid structured output after retries (route `llm_failed`). On real notes these two causes are reported separately.

Two alternative decision designs were compared on the development split:
- **judge:** the model sees the assertion and assigns the label;
- **hybrid:** the model sees the assertion, but the label comes from the deterministic comparison of its reading.

**Reverse verification (completeness).**
- **Inventory:** an independent inventory of source findings is built from the note alone (`inventory.py`), without consulting the extraction under test:
  - medication-list reconciliation (admission versus discharge lists, plus status cues in the hospital course);
  - discharge-diagnosis and past-medical-history lines;
  - a general symptom lexicon in the chief complaint, history and review of systems, with NegEx-style context rules.
- **Required findings:**
  - affirmed current patient symptoms;
  - confirmed or suspected current diagnoses;
  - discharge-list medications;
  - medications stopped or held.
- **Verification:** for each required finding, the verifier reads the passage and the names of same-category extracted concepts. It reports whether the finding is stated for the patient, which extracted concepts refer to it, and the context attributes. A deterministic comparison then labels the finding covered_correctly, covered_incorrect_context, missing or out_of_scope.

**Systems compared.**

| Id | System |
|---|---|
| A | Lexical only (historical style): case-insensitive substring presence; string coverage for completeness |
| B | Lexical + deterministic context rules (rules-v1) |
| C | BCSV comprehensive: lexical retrieval + small local LLM on every item |
| CS | BCSV selective: rules accept exact or alias matches with no context cue near any mention, no cue-bearing section, and no rule-detected mismatch; every other item goes to the LLM |
| D | Ablation: LLM without alignment (all note sentences as passages) |
| E / F | Ablations: forward only / reverse only |
| G | Ablation: alternative verifier models |

Each prompt contains one note only; concurrency is across notes.

## 4. Synthetic semantic challenge set (`synthetic.py`)
- **Notes:** fictional discharge summaries generated from vocabularies and phrasing templates written for this project, with assertion-level ground truth stored separately from the extractions.
- **Errors:** injected into the structured side only (the note stays consistent):
  - negation flips;
  - certainty flips (suspected or ruled out shown as confirmed);
  - temporality flips (historical, resolved or future shown as current);
  - experiencer flips (family shown as patient);
  - medication-status flips (stopped or held shown as continued);
  - dose changes;
  - hallucinated concepts;
  - omissions;
  - synonym substitutions (correct, but lexically different).
- **Contamination controls:**
  - vocabulary is split disjointly between dev and test;
  - template families 0–1 (dev) were available while rules-v1 was written, while families 2–3 (test) were written **after** rules-v1 was frozen and deliberately use constructions outside the cue lexicon (for example "has not resolved", "was not continued at discharge", "runs in the family", "remains on the differential");
  - test notes sometimes state a synonym or abbreviation instead of the canonical term;
  - routing, prompts and model choice were tuned on dev only;
  - an independent confirmation split (families 4–5, test vocabulary, seed 2026) was written later and run once with the design frozen in `experiments_2026/configs/frozen_confirm.json` (see `SYNTHETIC_AUDIT.md`);
  - `shortcut_balance` reports, for each attribute value of the extracted side, the share labelled supported, so attribute-only shortcuts can be checked.

## 5. Metrics (`metrics.py`)
**Zero-denominator conventions.**
- Precision = TP/(TP+FP); recall = TP/(TP+FN). Each is undefined (null) when its denominator is 0.
- F1 = 2TP/(2TP+FP+FN); undefined when 2TP+FP+FN = 0.

**Semantic extraction scoring (against assertion-level ground truth).**
- **Matching:** extracted and reference assertions are paired one-to-one by category and concept similarity of at least 0.9 (exact, alias or medication base name).
- **Counts:**
  - TP = a correct extracted assertion matched to an eligible (required) reference finding;
  - FP = an unmatched, or matched but incorrect, extracted assertion;
  - FN = an eligible finding with no correct extracted assertion.
- **Neutral items:** correct extractions of non-required findings (for example a correctly negated symptom) are counted separately and are neither TP nor FP.
- **Correctness modes:**
  - lexical: concept only;
  - lenient: no material attribute mismatch, unknown allowed;
  - strict: no material mismatch, and a reference-known polarity and medication on/off state must be stated.

**Forward detection.** The positive class is "not supported", that is, needs review (contradicted, not_established or ambiguous).
- Reported: precision, recall and F1, plus separate contradiction precision/recall/F1.
- False-support rate: the share of truly unsupported assertions labelled supported.
- Abstention rate and per-error-type detection rates.

**Reverse detection.** The positive class is "missing".
- A reference finding that the inventory never produced is "not flagged".
- Missing flags on inventory findings that match no required reference finding count as false positives ("spurious").
- The same is reported for incorrect-context detection.

**Independent recomputation.** `recheck.py` rebuilds forward and reverse confusion matrices from the saved per-item predictions and labels, without the evaluation code path, derives all metrics again, computes note-clustered paired differences between systems, and checks every stored metric (`synthetic_results/recheck/`).

**Statistics.**
- Point estimates come with note-clustered bootstrap 95% CIs (2,000 resamples, seed 0).
- The sampling unit is the note. Findings within a note are never resampled independently, and comparisons are paired on identical notes.

**Cost.** Recorded per run:
- model load time;
- per-call latency (median, p90, p99, max);
- per-note latency;
- LLM calls per item;
- prompt and completion tokens;
- peak GPU memory;
- wall time and notes per minute.

Projected GPU-hours for 5,000 notes assume the same hardware and schedule. No dollar costs are stated. Token and call counts are the primary cost comparison between verification configurations.

Wall-clock time depends on host load. On the full real-note cohort, the selective run overlapped an unrelated job on the neighbouring GPU. A controlled rerun on a 1,000-note subset under identical load (`experiments_2026/timing_rerun/`; made before the dose-comparison correction and not repeated afterwards) gave:
- a CS/C wall-clock ratio of 1.03;
- 28.6% fewer calls and 27.2% fewer tokens for CS.

The saving from selective routing is therefore in calls and tokens, not in elapsed GPU time.

## 6. Real notes (MIMIC-IV-Note)
**Cohort.** The same first 5,000 discharge-summary rows in local file order as the historical study (not random).

**Labels.** Real-note results are descriptive unless backed by labels:
- schema validity;
- item counts;
- lexical presence in the model-visible view;
- evidence-quote location;
- verifier label distributions;
- cost.

**Assertion count.** The count of extracted assertions is computed from the per-note outputs and independently from the per-note receipts (both 243,063 in the reported run), and broken down by category and context; 257 notes reach the 80-assertion cap.

**Model-based assessment.** A fixed, enriched sample of 200 CS forward labels (150 flagged, 50 supported) was assessed by two locally hosted judge models, gpt-oss-120b and Llama 3.3 70B Instruct. The judges saw the assertion and its passages but not the BCSV label. Protocol and aggregate results are in `experiments_2026/ai_judge/`. The results measure agreement with model judgments, not clinical accuracy.

## 7. Part B agentic audit rebuild (`audit_agent.py`)
**Unchanged from the historical study:**
- the 12 audit tools;
- the Landlock sandbox;
- agent protocol v2;
- the 28 synthetic held-out tasks (T29 excluded and never run);
- scoring v2.

**Changed:**
- the audit model is Gemma 4 26B-A4B-it, or gpt-oss-120b if tool calling proves inadequate;
- sampling uses each model's card defaults;
- `agents/run_agent.py` accepts two environment overrides (OpenClaw config file and sampling); the historical defaults are unchanged.

Tool-calling compatibility is checked first with the historical 40-probe suite.

## 8. Governance
**Data handling.**
- MIMIC text, views, outputs and predictions stay in a private run directory on the study server.
- Models are served on loopback with telemetry off, and the client refuses non-loopback endpoints and ignores proxy settings.
- Anything leaving the restricted environment passes `privacy.sanitize_tree`: closed key and string allowlists, finite numbers only, and short lists.

**Models.** No Qwen model was used for any new inference. Historical Qwen results are labelled historical.
