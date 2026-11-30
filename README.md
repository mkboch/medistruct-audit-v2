# medistruct-audit-v2

Code for **bidirectional semantic verification of extracted clinical assertions** (Bilateral Clinical Semantic Verification, BCSV).

A local language model extracts attribute-aware assertions (symptoms, diagnoses, medications, each with polarity, timing, certainty, experiencer and medication status) from discharge summaries. BCSV then checks the extraction in two directions:

- **Forward (faithfulness).** Lexical retrieval selects passages. A small local verifier model reads what they say about the concept *without seeing the extracted claim*, and a deterministic comparison labels each assertion supported, contradicted, not established or ambiguous.
- **Reverse (completeness).** An independent, rule-built inventory of source findings is matched against the extraction to flag missing or wrongly contextualised findings.

BCSV is compared with lexical-only and lexical-plus-rule baselines on semantic precision, recall and F1, and on measured computational cost (model calls, tokens, latency, GPU time). The repository also contains the code of the earlier extraction study (Part A) and agentic audit benchmark (Part B), which the 2026 rebuild re-runs with non-Qwen local models.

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
| `part_a_extraction/` | Extraction, evidence and roundtrip code of the earlier study (Part A), including the reference-set scorer |
| `part_b_agentic_audit/` | Agentic audit benchmark (Part B): audit tools, sandbox, protocol, synthetic tasks, scoring |
| `tests/` | Part A smoke tests on synthetic text |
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

The real-note experiments use the first 5,000 discharge summaries of MIMIC-IV-Note v2.2 (`medistruct_rebuild/restricted.py`):

- extraction;
- lexical evidence;
- descriptive verification;
- agreement with the collaborator-supplied 50-note reference set;
- roundtrip consistency.

They require credentialed access to MIMIC-IV-Note through PhysioNet under its data use agreement, and must be run on infrastructure you control. No MIMIC-IV-Note text, note- or patient-level outputs, identifiers or reference annotations are included in this repository. Only allowlist-sanitised aggregate results are provided.
