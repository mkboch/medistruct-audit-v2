# Reproducing the 2026 rebuild

**Assumptions:** Linux, Python 3.12, one or two NVIDIA GPUs with 80 GB, vLLM 0.33.0, and the pinned model revisions in `experiments_2026/configs/models.json`.

**Restricted steps** need your own credentialed MIMIC-IV-Note copy and must run on infrastructure you control.

## 1. Environments
```bash
python3.12 -m venv venv_rt && venv_rt/bin/pip install -r requirements/rebuild.txt         # client, tests, figures
python3.12 -m venv venv_vllm && venv_vllm/bin/pip install vllm==0.33.0                    # model serving
python3.13 -m venv venv_agentic && venv_agentic/bin/pip install -r requirements/agentic.txt # Part B tools/MCP
# download pinned weights (see models.json) into the Hugging Face cache, e.g.
venv_vllm/bin/python -c "from huggingface_hub import snapshot_download as s; s('mistralai/Ministral-3-14B-Instruct-2512', revision='d5c22c88d8d86ab6a1eb7a0a804720a111810dee')"
```
**Serving safety:** `serving.VLLMServer` serves on 127.0.0.1 with telemetry and Hub access disabled. `llm.LocalLLM` refuses non-loopback endpoints and ignores proxy variables.

## 2. CPU-only checks (no data, no GPU)
```bash
venv_rt/bin/python -m pytest -q medistruct_rebuild/tests
venv_rt/bin/python -m medistruct_rebuild.experiments data --out work/synthetic_data          # 40 dev + 120 test notes
venv_rt/bin/python -m medistruct_rebuild.experiments verify --data work/synthetic_data --split test --systems A,B --tag e4b --out work/synthetic_results
venv_rt/bin/python -m medistruct_rebuild.experiments data --out work/confirm_data --confirm 120 --seed 2026     # confirmation split
venv_rt/bin/python -m medistruct_rebuild.recheck --help                                                        # independent recomputation
```

## 3. Synthetic experiments (GPU, no restricted data)
```bash
# model-selection pilot on the DEV split (choices are frozen in experiments_2026/configs/frozen_choices.json)
venv_rt/bin/python -m medistruct_rebuild.pilot --models ministral-3-14b,gemma-4-12b-it --tasks compat,extract --data work/synthetic_data --gpu 0 --port 8106 --out work/pilot
venv_rt/bin/python -m medistruct_rebuild.pilot --models gemma-4-e4b-it --tasks verify --modes blind --rmode blind --systems C,CS --data work/synthetic_data --gpu 0 --port 8106 --out work/pilot
# TEST split: extraction, then verification with the frozen verifier
venv_rt/bin/python -m medistruct_rebuild.pilot --models ministral-3-14b,gemma-4-12b-it --tasks extract --data work/synthetic_data --split test --n-notes 120 --gpu 0 --port 8106 --out work/test_extract
venv_rt/bin/python -m medistruct_rebuild.serve_run --model gemma-4-e4b-it --gpu 0 --port 8106 --log work/sr -- \
  "venv_rt/bin/python -m medistruct_rebuild.experiments verify --data work/synthetic_data --split test --url \$LLM_URL --model \$LLM_MODEL --tag e4b --out work/synthetic_results --mode blind --rmode blind --systems A,B,CS,C,D"
```
The full queue used for the reported runs is described in `FINAL_EXECUTION_REPORT.md`.

## 4. Restricted experiments (authorised MIMIC-IV-Note copy, local server only)
The input is the first 5,000 rows of the `discharge` table, produced by `medistruct_rebuild/mimic_discharge_loader.py --limit 5000`.
```bash
R=private_runs/R2; IN=data_local/inputs_5k.jsonl; I=data_local/roundtrip_ids.csv   # note_id column: the fixed 50-note roundtrip subset
venv_rt/bin/python -m medistruct_rebuild.restricted extract --run $R --inputs $IN --model ministral-3-14b --gpu 0   # default attempt plan 60000:9000,60000:14000,30000:12000
venv_rt/bin/python -m medistruct_rebuild.restricted extract_summary --run $R --model ministral-3-14b
venv_rt/bin/python -m medistruct_rebuild.restricted stats   --run $R --inputs $IN
venv_rt/bin/python -m medistruct_rebuild.restricted verify  --run $R --systems A,B,CS --mode blind --rmode blind --model gemma-4-e4b-it --gpu 0 --tag _sel
venv_rt/bin/python -m medistruct_rebuild.restricted verify  --run $R --systems C --mode blind --rmode blind --model gemma-4-e4b-it --gpu 1 --tag _comp
venv_rt/bin/python -m medistruct_rebuild.restricted roundtrip --run $R --ids-csv $I --model ministral-3-14b --gpu 0
```
**Outputs:** each stage writes private files under `$R` (mode 700) and prints a sanitised aggregate (`sanitized_<stage>.json`). Only the sanitised files may leave the restricted environment.

## 5. Part B (synthetic, GPU)
```bash
venv_rt/bin/python -m medistruct_rebuild.audit_agent --model gemma-4-26b-a4b-it --gpu 0 --port 8126 --stage all
cd part_b_agentic_audit && ../venv_agentic/bin/python evaluation/scoring/aggregate.py --exp EXP_rebuild_gemma_4_26b_a4b_it \
    --tasks evaluation/tasks/tasks_heldout.json --exclude-task T29 --out-dir ../experiments_2026/aggregate_results/part_b
```
**Requirements:** OpenClaw 2026.11.6 (`environment/openclaw_npm/package.json`) and Node.js ≥ 24.16.

## 6. Tables and figures
```bash
venv_rt/bin/python -m medistruct_rebuild.report_main --root experiments_2026
```

## 7. Post-publication analyses (restricted server; aggregate outputs only)
Each directory below has its own README with the design and aggregate results.
- `experiments_2026/dose_correction/`: effect of the dose-comparison correction. The scripts are `det_dump.py` (run once with the pre-correction code and once with the corrected code), `det_compare.py`, `reread_v6.py` (targeted re-reads with the reported verifier models) and `reconcile_v6.py`.
- `experiments_2026/timing_rerun/`: controlled CS vs C timing on a 1,000-note subset (`make_subset.py`, `timing_verify.py`).
- `experiments_2026/ai_judge/`: blinded assessment of 200 real-note review items by two local judge models (`freeze_inputs.py`, `run_judge_rr.py`, `score_rr.py`). Its statistics tests run without data: `python -m pytest -q experiments_2026/ai_judge/tests`.
