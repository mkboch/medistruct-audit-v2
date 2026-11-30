# Final execution report: 2026 rebuild with Bilateral Clinical Semantic Verification

**Code base:** derived from the `medistruct-audit` code release (commit `3baa2ef`), with the 2026 rebuild added.

**Status:** published code release. The manuscript draft is under coauthor review and is not included.

All numbers below are read from the machine-readable files cited after each result.

## 1. What was implemented (`medistruct_rebuild/`)
| Module | Function |
|---|---|
| `schema.py` | Attribute-aware clinical assertion representation, enumerations, and JSON schemas for every model output. Legacy string arrays convert with all attributes `unknown`. |
| `textproc.py`, `extraction.py` | Model-agnostic extraction. Every attempt's model-visible text is saved with its hash; evidence quotes are located in the selected attempt's view; atomic, resumable, idempotent; failures recorded, never dropped. |
| `lexicon.py`, `rules.py`, `alignment.py` | Lexical alignment (exact, alias, overlap), NegEx-style context rules (rules-v1, frozen), medication normalisation. |
| `inventory.py` | Independent source-finding inventory for completeness (medication-list reconciliation, diagnosis lists, symptom lexicon); never reads the extraction. |
| `verifier.py` | BCSV forward and reverse verification in three decision designs (judge, hybrid, blind) plus a combo reverse mode. Systems A, B, C, CS and D; batched mode; selective routing. |
| `llm.py`, `serving.py`, `serve_run.py` | Loopback-only client (ignores proxies, checks the served model id), sequential vLLM server management with telemetry off, GPU memory monitoring. |
| `synthetic.py` | Synthetic semantic challenge set with disjoint dev/test vocabulary and templates, structure-only error injection, and shortcut checks. |
| `metrics.py` | Semantic P/R/F1 (lexical, lenient, strict), forward and reverse detection metrics, attribute accuracy, note-clustered bootstrap, latency summaries. |
| `privacy.py` | Allowlist sanitiser (closed key and string sets, numbers only). |
| `experiments.py`, `pilot.py`, `restricted.py`, `audit_agent.py` | Synthetic experiments, model-selection pilot, restricted MIMIC runner (sanitised output only), Part B rebuild driver. |
| `report.py`, `report_main.py` | Tables (LaTeX and CSV) and vector figures generated only from result files; `tables/SOURCES.md` maps each table to its inputs. |

**Changes to existing code:**
- `part_b_agentic_audit/agents/run_agent.py`: two environment overrides (OpenClaw config file and sampling); the historical defaults are unchanged.
- New config `configs/openclaw/openclaw.audit.gptoss.json5` (prepared, not used).
- `requirements/rebuild.txt`; `.gitignore` entries for LaTeX build files.

## 2. Models (all Apache-2.0, not gated; revisions pinned in `experiments_2026/configs/models.json`)
| Role | Model | Revision |
|---|---|---|
| Extractor (primary) | mistralai/Ministral-3-14B-Instruct-2512 | d5c22c88d8d8 |
| Extractor (alternative) | google/gemma-4-12B-it | 43c9d014b231 |
| Verifier (primary) | google/gemma-4-E4B-it | 4ecc2ba63bca |
| Verifier (alternatives) | mistralai/Ministral-3-8B-Instruct-2512, Ministral-3-3B-Instruct-2512 | d2ff65a33fc5, d07744a1b69c |
| Audit agent | google/gemma-4-26B-A4B-it | 4d7ae4984b7d |
| Audit agent fallback | openai/gpt-oss-120b | b5c939de8f75 (downloaded; not needed: Gemma passed 40/40 tool-calling probes) |

- **Serving:** vLLM 0.33.0; one model per NVIDIA H100 80GB (two GPUs used); temperature 0 for extraction and verification.
- **Audit agent sampling:** model-card defaults (temperature 1.0, top-p 0.95, top-k 64).
- **Qwen:** no Qwen model was used for any new inference.
- **Frozen choices:** recorded in `experiments_2026/configs/frozen_choices.json` before any test-split or real-note run.

## 3. What was executed and the results
### 3.1 Model selection (synthetic dev, 40 notes; `synthetic_results/dev_pilot/`)
- **Extractors:** strict F1 was 0.847 for Ministral 3 14B and 0.760 for Gemma 4 12B.
- **Verifier design:** the blind design was best for Gemma 4 E4B, with a mean dev F1 of 0.928, against 0.909 for blind with combo reverse and 0.842 for judge.
- **Rules on dev:** rules-v1 reached forward flag F1 0.951 on dev phrasing.

### 3.2 Synthetic test and independent confirmation split (`tables/synthetic_test.csv`, `tables/synthetic_confirm.csv`)
The test families were rewritten after the rules were frozen. The confirmation split (families 4–5, seed 2026) was written later, frozen with hashes in `configs/frozen_confirm.json`, and run once. See `SYNTHETIC_AUDIT.md`.

| System | Test flag F1 [95% CI] | Confirm flag F1 [95% CI] | Confirm false support | Confirm omission F1 | Confirm tokens/item |
|---|---|---|---|---|---|
| A lexical | 0.345 [0.326, 0.365] | 0.365 [0.345, 0.385] | 0.758 | 0.919 | 0 |
| B lexical + rules | 0.757 [0.742, 0.773] | 0.834 [0.818, 0.850] | 0.104 | 0.919 | 0 |
| CS BCSV selective | 0.920 [0.907, 0.932] | 0.910 [0.895, 0.922] | 0.080 | 0.807 | 325 |
| C BCSV comprehensive | 0.936 [0.926, 0.947] | 0.943 [0.932, 0.953] | 0.005 | 0.810 | 475 |
| D no alignment | 0.914 [0.900, 0.928] | 0.921 [0.907, 0.932] | 0.008 | 0.813 | 1,460 |

**Paired differences on the confirmation split** (note-clustered; `tables/paired_differences.csv`):
- flag F1: CS − B +0.075 [+0.062, +0.091]; C − B +0.109 [+0.094, +0.124]; C − CS +0.033 [+0.024, +0.043];
- omission F1: CS − B −0.111 [−0.160, −0.063].

**Positive result:** faithfulness checking improved over lexical matching and the rules on both splits.

**Negative result (kept):** completeness checking did not improve. BCSV omission F1 was below lexical coverage on both splits (recall about 0.69). It stayed below lexical coverage even with an oracle inventory on test (0.866–0.871 vs 0.983).

**Ablations (test):**
- batched verification (8 per call) reduced forward F1 to 0.715;
- the attribute-prior shortcut reaches 0.612.

**Alternative verifiers** (`tables/verifier_comparison.csv`):
- Ministral 3 8B was a weaker forward verifier (CS 0.874 test, 0.843 confirm) but a better omission detector (0.885 test, 0.930 confirm);
- Ministral 3 3B was weaker on both.

### 3.3 Extractor-generated (natural) errors (`tables/synthetic_extraction.csv`, `tables/synthetic_natural_errors.csv`)
| Split | Extractor | Strict F1 [95% CI] |
|---|---|---|
| test | Ministral 3 14B | 0.843 [0.825, 0.860] |
| test | Gemma 4 12B | 0.779 [0.746, 0.810] |
| confirm | Ministral 3 14B | 0.856 [0.840, 0.871] |
| confirm | Gemma 4 12B | 0.728 [0.702, 0.752] |

**Forward flag F1 on the extractors' own errors** (labels derived automatically), CS − B paired difference (Ministral, Gemma):
- test: +0.225 and +0.237;
- confirmation: +0.101 and +0.076.

On natural errors CS was better than C, and CS's false-support rate was higher than B's on the test split. Natural omissions were too rare (5–22) to estimate completeness.

### 3.4 Independent recomputation (`synthetic_results/recheck/`)
`recheck.py` rebuilt every confusion matrix from the saved predictions and labels. It reproduced every stored metric exactly (6 of 6 files, all systems).

### 3.5 MIMIC-IV-Note, first 5,000 discharge summaries, uniform run R2 (`aggregate_results/mimic/`)
R1 (budget raised part-way through) is superseded and kept only in `aggregate_results/mimic_R1_superseded/`.

**Extraction** (attempt plan 9,000 / 14,000 / 12,000 output tokens for all notes):
- **Validity:** 4,991 / 5,000 schema-valid (99.82%). Selected attempts were 4,753 / 236 / 2. Of 5,258 attempts, 260 were truncated and 7 malformed.
- **Assertion count:** 243,063, computed from the outputs and independently from the receipts.
  - by category: symptoms 84,759; diagnoses 85,447; medications 72,857; median 48 per note;
  - collapsing to affirmed legacy items gives 102,786; mention-level gives 233,227;
  - 1,839 exact duplicates; 257 notes at the 80-assertion cap.
- **Lexical evidence:** 58.8% of concepts appear verbatim in the note and 63.1% of evidence quotes were located. Historical-style anchor coverage is 24.7% capped and 58.2% uncapped.
- **Throughput:** 12.73 notes/min per H100; 6.55 GPU-hours per 5,000 notes.

**Verification (descriptive only; no assertion-level labels):**

| System | Supported | Contradicted | Not established | Missing / note | Calls / item | Tokens (M) | GPU-h |
|---|---|---|---|---|---|---|---|
| A | 0.588 | 0 | 0.412 | 15.03 | 0 | 0 | – |
| B | 0.387 | 0.208 | 0.404 | 13.19 | 0 | 0 | – |
| CS | 0.644 | 0.276 | 0.061 | 3.50 | 0.73 | 148.1 | 3.28 |
| C | 0.620 | 0.298 | 0.061 | 3.52 | 1.01 | 202.5 | 2.72 |

**Selective vs comprehensive:**
- Selective verification cut calls by 28% and tokens by 27%, but its wall time was longer.
- During the CS run only, an unrelated job used the neighbouring GPU; mean latency per call was 1.56 s against 1.05 s at similar prompt length.
- Wall time is therefore not compared, and no wall-clock saving is claimed.
- Verification cost 0.50 (CS) and 0.41 (C) of the extraction GPU time.

**Gold50 agreement** (existing non-blind, collaborator-supplied reference), micro-F1 for symptoms / diagnoses / medications:

| Output | Lexical | Normalised |
|---|---|---|
| Archived historical Qwen2.5 outputs | 0.328 / 0.262 / 0.506 | 0.336 / 0.331 / 0.892 |
| New extractor, affirmed | 0.221 / 0.109 / 0.487 | 0.230 / 0.137 / 0.720 |
| New extractor, affirmed + CS filter | 0.218 / 0.122 / 0.485 | – |

**Fairness check:**
- The archived Qwen outputs are identical to the predictions shown to annotators.
- The reference lists were heavily edited: 75 / 229, 64 / 219 and 53 / 426 items repeat a displayed item verbatim, and 0 / 1 / 2 notes have an unchanged list.
- Agreement therefore favours the historical model and is not an accuracy comparison.

**Roundtrip** (50 notes, 49 completed):
- mention Jaccard 0.647 / 0.614 / 0.739;
- attribute-aware Jaccard 0.582 / 0.502 / 0.462.

### 3.6 Part B rebuild (28 synthetic tasks, scoring v2; `aggregate_results/part_b/`)
| Condition | Task F1 [95% CI] | Exact match | Reports |
|---|---|---|---|
| Checklist | 0.962 [0.887, 1.000] | 0.929 | 28/28 |
| Gemma 4 26B-A4B + tools | 0.869 [0.782, 0.938] | 0.679 | 84/84 |
| Without tools | 0.279 [0.151, 0.407] | 0.155 | 61/84 |

- **Paired B − A:** task F1 −0.093 [−0.199, 0.017]; exact match −0.250 [−0.429, −0.083].
- **Historical comparison:** the historical Qwen3.5 values (0.962 / 0.876 / 0.350) remain historical.

## 4. Tests
Run on 2026-11-29 on a clean copy of the working tree (no `.git`) on the study server.

| Suite | Result |
|---|---|
| `medistruct_rebuild/tests` (34 tests) | **pass**. Covers schema, coercion, legacy conversion, view provenance, quote offsets, sections, context rules, medication status, retrieval, synthetic offsets and determinism, disjoint vocabulary, label consistency, error injection, inventory, rule verification, metrics and zero denominators, bootstrap, latency, both sanitisers, the local-only endpoint, LLM retries and invalid responses, extraction resume and failure recording, router safety, and an end-to-end restricted-runner check on synthetic notes. |
| Part B audit-core and scoring regression tests | 21/21 pass |
| Part A smoke tests | 6/7 in the rebuild environment. The failing CLI-parsing test needs the `openai` package used by the historical Part A scripts, which this environment does not install. Part A code is unchanged from `3baa2ef`, where 7/7 passed. |
| Independent recomputation (`recheck.py`) | all stored synthetic metrics reproduced exactly |
| Manuscript | compiles without errors or undefined references (12 pages); every number in the text was matched against a result file or table, and the six derived values (attempt-plan settings, two sums, two rounded per-call token counts, the cohort patient count from the earlier release) were checked by hand |

## 5. Release audit (after the final modifications)
Run on 2026-11-29 on the same clean copy.
- **Gitleaks 8.30.1:** 0 findings.
- **Private paths, usernames, hosts:** 0.
- **Restricted-corpus 8-word shingle scan** (run on the study server; counts and line numbers only):
  - `medistruct_rebuild/synthetic.py`: 5 shingles. Four are standard drug–dose–route–frequency tuples in the medication vocabulary; one is the generic discharge-instruction phrase "You were admitted to the hospital and treated…". The file is not changed, because it is hashed in the frozen confirmation protocol.
  - `medistruct_rebuild/tests/test_core.py`: 10 shingles, all in a synthetic medication-list fixture ("Discharge Medications: 1. Aspirin 81 mg PO daily").
  - `experiments_2026/aggregate_results/part_b/scores_runs.csv`: 6 shingles, all numbers and identifiers.
  - All are generic, not unique clinical text, and none contains patient information.
- **Identifier patterns:**
  - the only note-ID-shaped string is the impossible placeholder `00000000-DS-0` in a test;
  - the 8-digit numbers are token counts;
  - the e-mail address is the public correspondence address on the manuscript.
- **Restricted data:** no MIMIC text, per-note outputs, note IDs, reference labels or patient-level predictions are in the working tree. Real-note results are allowlist-sanitised aggregates only.

**Files eligible for release (pending authorisation):**
- `medistruct_rebuild/`;
- `experiments_2026/` (configs, synthetic summaries, sanitised MIMIC aggregates, Part B scores, tables, figures);
- `docs/rebuild_2026/`;
- `requirements/rebuild.txt`;
- the `run_agent.py` change and the gpt-oss config.

**Files that must remain private** (study server, `~/medistruct_rebuild/runs/R1` and `R2`, mode 700):
- per-note views, outputs and receipts;
- verification predictions;
- roundtrip regenerations;
- unsanitised summaries;
- server logs;
- per-run agent traces.

## 6. Scope, limitations and open items
- **Real-note semantic validity:** assertion-level clinical semantic validation on real notes is outside the scope of this study and a potential future extension. MIMIC verifier proportions are descriptive. Gold50 is reported as agreement with the existing non-blind reference.
- **Completeness:** BCSV omission detection underperformed lexical coverage. A hybrid design (lexical omissions plus model-based context checks) is suggested but **not evaluated**.
- **Synthetic set:**
  - template-based and written by the project;
  - the confirmation templates are independent of tuning but not of authorship;
  - error injection is asymmetric (shortcut F1 0.612);
  - natural-error labels are automatic.
- **80-assertion cap:** 257 real notes reached it.
- **GPU sharing:** an unrelated job took GPU 6 during the final stages. Two R2 stages refused to start on the occupied GPU and were rerun unchanged on GPU 7.
- **Manuscript:** the draft is marked for coauthor review. Author order, affiliations, funding and the AI-assistance declaration need author confirmation.
- **Not done:**
  - gpt-oss Part B (not needed under the frozen rule);
  - semantic verification of roundtrip outputs.

## 7. Locations
| Item | Location |
|---|---|
| Method and metric definitions | `docs/rebuild_2026/METHODS.md` |
| Phase 0 audit | `docs/rebuild_2026/INITIAL_AUDIT.md` |
| Reproduction commands | `docs/rebuild_2026/REPRODUCE.md` |
| Tables, figures, sources | `experiments_2026/tables/` (with `SOURCES.md`), `experiments_2026/figures/` (PDF and SVG) |
| Synthetic-set audit | `docs/rebuild_2026/SYNTHETIC_AUDIT.md` |
