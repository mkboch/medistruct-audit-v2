# medistruct-audit-v2

**Cost-Aware Bidirectional Verification of Clinical Assertions Extracted from Discharge Summaries by Local Language Models**

**Status:** Preprint, manuscript version 6 (27 pages). The manuscript's Code Availability statement cites the commit of this repository that corresponds to that version.

## Authors

- Md Motaleb Hossen Manik¹
- Mannudeep K. Kalra³
- Ana Lucia Guzman Botero³
- Pingkun Yan²
- Ge Wang²\* (corresponding author)

¹ Department of Computer Science, Rensselaer Polytechnic Institute, Troy, NY, USA  
² Department of Biomedical Engineering, Rensselaer Polytechnic Institute, Troy, NY, USA  
³ Department of Radiology, Massachusetts General Hospital, Boston, MA, USA

\*Correspondence: wangg6@rpi.edu

## Overview

Code, synthetic data and aggregate results for **Bidirectional Clinical Semantic Verification (BCSV)** of clinical assertions extracted from discharge summaries by locally hosted language models.

A local extractor (Ministral 3 14B) turns each note into attribute-aware assertions: symptoms, diagnoses and medications, each with polarity, temporality, certainty, experiencer, medication status and dose. BCSV then checks the extraction in two directions:

- **Forward (faithfulness).** Lexical retrieval selects candidate passages. A small local verifier (Gemma 4 E4B) reads what they say about the concept *without seeing the extracted attributes*. A deterministic comparison then labels each assertion supported, contradicted, not established or ambiguous. Doses are compared numerically, with mass units converted to mg.
- **Reverse (completeness).** An independent, rule-built inventory of source findings is checked against the extraction for missing or wrongly contextualised findings.
- **Selective routing (CS).** Cue-free exact or alias matches are accepted without a model call. Comprehensive verification (C) sends every item to the model.

## Evaluations

| Evaluation | Data | What is reported | Where |
|---|---|---|---|
| Synthetic faithfulness and completeness | Two author-generated 120-note splits (test, independent confirmation) with assertion-level truth; injected and extractor-made errors | Flag F1, false support, omission and wrong-context F1 against lexical (A) and rule (B) baselines and a no-alignment comparator (D) | `experiments_2026/synthetic_results/`, `tables/synthetic_*` |
| Real-note application | First 5,000 MIMIC-IV-Note v2.2 discharge summaries (4,991 schema-valid extractions) | Descriptive label distributions only (no reference labels), lexical traceability, roundtrip stability, model calls and tokens | `aggregate_results/mimic/`, `tables/mimic_*` |
| Model-based (AI-judge) assessment | 200 real-note review items (150 BCSV-flagged, 50 supported), frozen before judging | Judge-confirmed flag proportion and disagreement on BCSV-supported assertions (Wilson 95% CIs), between-judge and between-pass Cohen's kappa. Judges: gpt-oss-120b and Llama 3.3 70B Instruct, run locally. This measures agreement with model judgments, not clinical accuracy. | `experiments_2026/ai_judge/`, `tables/ai_judge*` |
| Controlled timing | 1,000-note random subset, CS and C under identical load (C, CS, CS, C) | Wall-clock, calls, tokens, latency. Selective routing used 28.6% fewer calls and 27.2% fewer tokens, with a wall-clock ratio of 1.03 (no wall-clock saving). | `experiments_2026/timing_rerun/`, `tables/timing_rerun` |
| Agentic audit (side study) | 28 synthetic research-artifact audit tasks | Deterministic checklist vs tool-using Gemma 4 26B-A4B agent | `part_b_agentic_audit/`, `tables/partb_rebuild` |

**Dose-comparison correction.** An earlier parser read "1,000 mg" as "0 mg" and treated 1 g and 1,000 mg as different. The correction:
- changed no synthetic result and none of the 200 review items;
- changed a small number of real-note labels, documented with exact bounds in `experiments_2026/dose_correction/`.

The manuscript and `tables/mimic_verification` report the corrected labels. The labels as originally measured are kept in `tables/mimic_verification_original`.

**Timing runs and the correction.** The controlled timing runs were made **before** the correction and were not rerun afterwards. The correction does not alter any model call apart from the rare routing changes reported in `dose_correction/`.

**The `ambiguous` label** covers two cases:
- conflicting source statements;
- a verifier call that returned no valid structured output after retries.

Real-note tables report the two separately.

## Repository layout

| Path | Contents |
|---|---|
| `medistruct_rebuild/` | BCSV implementation: schema, extraction, alignment, context rules (including dose comparison), source-finding inventory, verifier, synthetic generator, metrics, independent recomputation (`recheck.py`), privacy sanitiser, local vLLM serving, restricted-data runner, table and figure generation (`report_main.py`), tests |
| `synthetic_data/dev_test/`, `synthetic_data/confirm/` | Synthetic discharge summaries with assertion-level ground truth, injected-error extractions and labels (dev, test and confirmation splits) |
| `experiments_2026/configs/` | `models.json` (pinned extractor, verifier and audit-agent revisions; frozen), `judge_models.json` (AI-judge revisions and serving settings), frozen design choices and confirmation protocol (source-file hashes) |
| `experiments_2026/synthetic_results/` | Synthetic experiment summaries, model-selection pilot, natural-error results, independent recheck |
| `experiments_2026/aggregate_results/` | Allowlist-sanitised aggregates of the MIMIC-IV-Note runs (no text, no identifiers) and Part B scores |
| `experiments_2026/dose_correction/` | Dose-correction analysis: scripts and aggregate results |
| `experiments_2026/ai_judge/` | AI-judge protocol, instructions (`judge_prompt.md`), scripts, statistics tests and aggregate results |
| `experiments_2026/timing_rerun/` | Controlled timing scripts and aggregate results |
| `experiments_2026/tables/`, `experiments_2026/figures/` | Tables (LaTeX and CSV) and figures generated by `report_main.py` from the result files; `tables/SOURCES.md` maps each table to its inputs |
| `experiments_2026/tests/` | Consistency checks between results, generated tables, configurations and manuscript values |
| `docs/rebuild_2026/` | Methods, synthetic-set audit, reproduction commands, execution report |
| `part_b_agentic_audit/` | Agentic audit benchmark (Part B) |
| `requirements/` | Python requirements |

## Environment

Linux, Python 3.12, NVIDIA GPUs with 80 GB memory for model serving, and vLLM 0.33.0. Two GPUs were used, with tensor parallelism 2 for the judge models.

```bash
python3.12 -m venv venv_rt && venv_rt/bin/pip install -r requirements/rebuild.txt          # client, tests, figures
python3.12 -m venv venv_vllm && venv_vllm/bin/pip install vllm==0.33.0                     # model serving
python3.13 -m venv venv_agentic && venv_agentic/bin/pip install -r requirements/agentic.txt  # Part B tools
```

Model weights are downloaded from Hugging Face at pinned revisions:
- **`experiments_2026/configs/models.json`:** Ministral 3 14B / 8B / 3B Instruct and Gemma 4 E4B / 12B / 26B-A4B.
- **`experiments_2026/configs/judge_models.json`:** the AI judges.
  - gpt-oss-120b at `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` (Apache-2.0);
  - Llama 3.3 70B Instruct at `6f6073b423013f6a7d4d9f39144961bfbfbc386b` (Llama 3.3 Community License; gated).

Models are served on 127.0.0.1 only, with telemetry disabled.

## Running the synthetic experiments and checks

No restricted data and, for the rule baselines, no GPU are needed.

```bash
# unit, end-to-end and consistency tests
venv_rt/bin/python -m pytest -q medistruct_rebuild/tests experiments_2026/ai_judge/tests experiments_2026/tests

# (optional) regenerate the synthetic splits; the copies used in the study are in synthetic_data/
venv_rt/bin/python -m medistruct_rebuild.experiments data --out work/synthetic_data
venv_rt/bin/python -m medistruct_rebuild.experiments data --out work/confirm_data --confirm 120 --seed 2026

# lexical (A) and lexical + rules (B) baselines on the test split
venv_rt/bin/python -m medistruct_rebuild.experiments verify --data synthetic_data/dev_test --split test \
    --systems A,B --out work/synthetic_results

# BCSV with the frozen verifier (Gemma 4 E4B, blind reading), served locally on one GPU
venv_rt/bin/python -m medistruct_rebuild.serve_run --model gemma-4-e4b-it --gpu 0 --port 8106 --log work/sr -- \
  "venv_rt/bin/python -m medistruct_rebuild.experiments verify --data synthetic_data/dev_test --split test \
     --url \$LLM_URL --model \$LLM_MODEL --tag e4b --out work/synthetic_results --mode blind --rmode blind --systems A,B,CS,C,D"

# all tables and the architecture figure from the committed result files (overwrites only the files it generates)
venv_rt/bin/python -m medistruct_rebuild.report_main --root experiments_2026
```

For the confirmation split, use `--data synthetic_data/confirm --split confirm`. Other entry points:
- **Extractor runs and natural-error evaluation:** `medistruct_rebuild.pilot` and `experiments natural`.
- **Independent recomputation of all metrics:** `medistruct_rebuild.recheck`.

`docs/rebuild_2026/REPRODUCE.md` lists the full commands.

## MIMIC-IV-Note experiments

The real-note experiments use the first 5,000 discharge summaries of MIMIC-IV-Note v2.2. They are selected with `medistruct_rebuild/mimic_discharge_loader.py --limit 5000` and run with `medistruct_rebuild/restricted.py`:
- extraction and lexical evidence;
- descriptive selective and comprehensive verification;
- roundtrip consistency on a fixed 50-note subset;
- the dose-correction reconciliation, the controlled timing rerun and the AI-judge assessment (scripts in the corresponding `experiments_2026/` directories).

### Data

These experiments require credentialed access to MIMIC-IV-Note through PhysioNet under its data use agreement, and must be run on infrastructure you control. This repository contains none of the following:
- clinical note text;
- note- or patient-level derived outputs or identifiers;
- the 200 review items, their reference key, or item-level judgments and rationales.

Only allowlist-sanitised or hand-audited aggregate results are provided.
