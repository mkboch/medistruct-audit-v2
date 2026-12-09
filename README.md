# medistruct-audit-v2

**Cost-Aware Bidirectional Verification of Clinical Assertions Extracted from Discharge Summaries by Local Language Models**

**Status:** Preprint (version 6).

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

Code for **bidirectional semantic verification of extracted clinical assertions** (Bidirectional Clinical Semantic Verification, BCSV).

A local language model extracts attribute-aware assertions (symptoms, diagnoses, medications, each with polarity, timing, certainty, experiencer and medication status) from discharge summaries. BCSV then checks the extraction in two directions:

- **Forward (faithfulness).** Lexical retrieval selects passages. A small local verifier model reads what they say about the concept *without seeing the extracted claim*, and a deterministic comparison labels each assertion supported, contradicted, not established or ambiguous.
- **Reverse (completeness).** An independent, rule-built inventory of source findings is matched against the extraction to flag missing or wrongly contextualised findings.

BCSV is compared with lexical-only and lexical-plus-rule baselines on semantic precision, recall and F1, and on measured computational cost (model calls, tokens, latency, GPU time). The repository also contains the agentic audit benchmark of the earlier study (Part B), which the rebuild re-runs with a different local audit model.

## Repository layout

| Path | Contents |
|---|---|
| `medistruct_rebuild/` | BCSV implementation: schema, extraction, alignment, context rules, source-finding inventory, verifier, synthetic generator, metrics, independent recomputation (`recheck.py`), privacy sanitiser, local vLLM serving, restricted-data runner, report and figure generation, tests |
| `synthetic_data/dev_test/`, `synthetic_data/confirm/` | Synthetic discharge summaries with assertion-level ground truth, injected-error extractions and labels (dev, test and confirmation splits) used in the study |
| `experiments_2026/configs/` | Pinned model revisions and serving settings, frozen design choices, frozen confirmation protocol (source-file hashes) |
| `experiments_2026/synthetic_results/` | Synthetic experiment summaries, model-selection pilot, natural-error results, independent recheck |
| `experiments_2026/aggregate_results/` | Allowlist-sanitised aggregate results of the MIMIC-IV-Note runs (no text, no identifiers) and Part B scores |
| `experiments_2026/tables/`, `experiments_2026/figures/` | Tables (LaTeX and CSV) and figures generated from the result files; `tables/SOURCES.md` maps each table to its inputs |
| `docs/rebuild_2026/` | Methods, synthetic-set audit, reproduction commands, execution report |
| `part_b_agentic_audit/` | Agentic audit benchmark (Part B): audit tools, sandbox, protocol, synthetic tasks, scoring |
| `requirements/` | Python requirements |

## Environment

Linux, Python 3.12, NVIDIA GPUs with 80 GB memory for model serving (two were used), and vLLM 0.33.0.

```bash
python3.12 -m venv venv_rt && venv_rt/bin/pip install -r requirements/rebuild.txt          # client, tests, figures
python3.12 -m venv venv_vllm && venv_vllm/bin/pip install vllm==0.33.0                     # model serving
python3.13 -m venv venv_agentic && venv_agentic/bin/pip install -r requirements/agentic.txt  # Part B tools
```

Model weights are downloaded from Hugging Face at the revisions pinned in `experiments_2026/configs/models.json`:

- Ministral 3 14B / 8B / 3B Instruct;
- Gemma 4 E4B / 12B / 26B-A4B.

Models are served on 127.0.0.1 only, with telemetry disabled.

## Running the synthetic experiments

No restricted data and, for the rule baselines, no GPU are needed.

```bash
# unit and end-to-end tests
venv_rt/bin/python -m pytest -q medistruct_rebuild/tests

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
```

For the confirmation split, use `--data synthetic_data/confirm --split confirm`.

- **Extractor runs and natural-error evaluation:** `medistruct_rebuild.pilot` and `experiments natural`.
- **Independent recomputation of all metrics:** `medistruct_rebuild.recheck`.
- **Tables and figures:** `python -m medistruct_rebuild.report_main --root experiments_2026`.

`docs/rebuild_2026/REPRODUCE.md` lists the full commands.

## MIMIC-IV-Note experiments

The real-note experiments use the first 5,000 discharge summaries of MIMIC-IV-Note v2.2 (selected with `medistruct_rebuild/mimic_discharge_loader.py --limit 5000`; runner `medistruct_rebuild/restricted.py`):

- extraction;
- lexical evidence;
- descriptive verification;
- roundtrip consistency (a fixed 50-note subset of the cohort).

### Data

These experiments require credentialed access to MIMIC-IV-Note through PhysioNet under its data use agreement, and must be run on infrastructure you control. No clinical note text, note- or patient-level derived outputs, or identifiers are included in this repository. Only allowlist-sanitised aggregate results are provided.

### Later analyses

- **`experiments_2026/dose_correction/`:** the dose-comparison correction and its measured effect on all reported results. In short:
  - doses with thousands separators are now parsed correctly;
  - gram and microgram doses are compared in milligrams;
  - no synthetic result changed.
- **`experiments_2026/timing_rerun/`:** selective vs comprehensive verification under identical load. Selective routing used 28.6% fewer calls and 27.2% fewer tokens, but its wall-clock time was 1.03 times that of comprehensive verification.
- **`experiments_2026/ai_judge/`:** a blinded assessment of 200 real-note BCSV labels by two locally hosted judge models (gpt-oss-120b and Llama 3.3 70B Instruct). The directory holds the protocol, code and aggregate results only. The results measure agreement with model judgments, not clinical accuracy.

The review items, the reference key, item-level judgments and rationales are restricted data and are not published.

## Note on the `ambiguous` label

The forward label `ambiguous` covers two cases:
- the source passages make conflicting statements;
- the verifier call returned no valid structured output after retries (route `llm_failed`).

Real-note summaries report the two separately.
