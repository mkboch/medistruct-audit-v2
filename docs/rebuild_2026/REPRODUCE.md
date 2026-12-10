# Reproducing the 2026 rebuild

**Assumptions:** Linux, Python 3.12, one or two NVIDIA GPUs with 80 GB, vLLM 0.33.0, and the pinned model revisions in `experiments_2026/configs/models.json` (judges: `experiments_2026/configs/judge_models.json`).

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
venv_rt/bin/python -m pytest -q medistruct_rebuild/tests experiments_2026/ai_judge/tests experiments_2026/tests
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
venv_rt/bin/python -m pytest -q experiments_2026/tests      # regenerated tables must equal the committed ones
```
**What `report_main` does:**
- It overwrites only the files it generates; other files in `tables/` and `figures/` are kept.
- It writes CSV and LaTeX with LF line endings, so regenerated tables are byte-identical to the committed ones.

**Inputs:** besides the synthetic and sanitised MIMIC results, it reads:
- `dose_correction/results/reconcile_v6.json` for the final MIMIC verification table (`mimic_verification`, manuscript Table 8). The labels as measured before the correction are written to `mimic_verification_original`.
- `ai_judge/results/scores_rr.json` for `ai_judge` and `ai_judge_breakdown`.
- `timing_rerun/results/timing_rerun_summary.json` for `timing_rerun`.

**Figures:** the data figures in the repository were produced with Matplotlib 3.10.9, and the architecture figure (updated for version 6) with 3.10.7. Other Matplotlib versions give byte-different but visually equivalent files, so only the tables are compared byte for byte.

## 7. Analyses added for manuscript version 6 (restricted server; aggregate outputs only)
Each directory has its own README with the design and aggregate results. The order of events matters for interpretation:

1. **Controlled timing rerun** (`experiments_2026/timing_rerun/`: `make_subset.py`, `timing_verify.py`).
   - **Design:** CS and C on a 1,000-note random subset under identical load, in the order C, CS, CS, C.
   - **Timing relative to the correction:** these runs were made *before* the dose-comparison correction and were **not** rerun afterwards. They therefore used the pre-correction comparison.
   - **Why that does not matter:** the correction changes no model call apart from the rare routing changes reported in `dose_correction/` (47 forward and 98 reverse routing decisions among 383,315 full-cohort items). It cannot affect the cost comparison.
2. **AI-judge assessment** (`experiments_2026/ai_judge/`: `freeze_inputs.py`, `run_judge_rr.py`, `score_rr.py`).
   - **Design:** 200 real-note review items, frozen before judging; gpt-oss-120b and Llama 3.3 70B Instruct; round robin with two passes, pass 1 primary.
   - **Settings:** judge revisions and serving settings are in `experiments_2026/configs/judge_models.json`.
   - **Effect of the correction:** none of the 200 items changes label under it.
   - **Tests without data:** the statistics tests run with `python -m pytest -q experiments_2026/ai_judge/tests`.
3. **Dose-comparison correction** (`experiments_2026/dose_correction/`).
   - **Scripts:**
     - `det_dump.py`, run once with the pre-correction code and once with the corrected code;
     - `det_compare.py`;
     - `reread_v6.py`, for targeted re-reads with the reported verifier models;
     - `reconcile_v6.py`.
   - **Effect:** no synthetic result changed, and the real-note label changes are given with exact bounds.

The frozen configurations (`configs/models.json`, `configs/frozen_choices.json`, `configs/frozen_confirm.json`) are historical records and are not modified. `experiments_2026/tests/test_published_results.py` checks their hashes.
