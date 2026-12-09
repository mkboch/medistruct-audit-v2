# Model-based assessment of real-note review items

Code, instructions and **aggregate** results for the AI-judge assessment of 200 real-note BCSV labels (Methods,
"Model-based assessment of real-note review items"). The review items, the reference key, the per-item judgments and
the judges' rationales contain or derive from MIMIC-IV-Note text and are **not** part of this repository; they remain
on the credentialed study server.

## Protocol

- **Items:** 200 assertions sampled (seed 2026) from the selective (CS) forward labels of the 5,000-note
  MIMIC-IV-Note run: 150 flagged (116 contradicted, 26 not established, 8 ambiguous; 50 per category) and 50 supported
  (17 symptoms, 16 diagnoses, 17 medications; 30 sent to the verifier, 20 accepted by the router); at most two items
  per note (192 notes). The set was frozen and checksummed (`freeze_inputs.py`) before judging; the composition is
  fixed, not resampled.
- **Judge input:** the extracted assertion (category, concept, attributes, dose) and the passages retrieved for it by
  the verifier; never the BCSV label, reason, route or verifier model. Instructions: `judge_prompt.md`
  (SHA-256 `e1b475837d336c832c25f1dbab53794124a6f86154b47a2b0ae71649a9093950`; its examples are invented text).
- **Judges:** gpt-oss-120b (`openai/gpt-oss-120b` @ `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, reasoning effort
  medium; Apache-2.0) and Llama 3.3 70B Instruct (`meta-llama/Llama-3.3-70B-Instruct` @
  `6f6073b423013f6a7d4d9f39144961bfbfbc386b`, bfloat16; Llama 3.3 Community License).
- **Serving:** vLLM 0.33.0 on 127.0.0.1, offline, two H100 80 GB GPUs with tensor parallelism 2; greedy decoding
  (temperature 0, top-p 1, seed 0); schema-constrained JSON with one retry.
- **Design:** round robin gpt-oss pass 1, Llama pass 1, gpt-oss pass 2, Llama pass 2, with seeded item permutations
  and full unloading between models (`run_judge_rr.py`). Pass 1 is primary; pass 2 measures repeatability.
- **Metrics** (`score_rr.py`, `stats_util.py`): a BCSV flag is *judge-confirmed* when the judge does not answer
  Supported. Judge-confirmed flag proportion (n = 150) and disagreement on BCSV-supported assertions (n = 50), each
  with Wilson 95% intervals; Cohen's kappa between judges and between passes.

These quantities measure agreement with model judgments on an enriched sample. They are not clinical accuracy and not
cohort error rates.

## Results (pass 1; `results/scores_rr.json`)

| Judge | Judge-confirmed flags (n = 150) | Disagreement on BCSV-supported (n = 50) | Repeatability kappa |
|---|---|---|---|
| gpt-oss-120b | 120, 0.800 [0.729, 0.856] | 9, 0.180 [0.098, 0.308] | 0.78 (29 verdicts changed) |
| Llama 3.3 70B Instruct | 88, 0.587 [0.507, 0.662] | 4, 0.080 [0.032, 0.188] | 1.00 |

- **Between judges (pass 1):** kappa 0.544 over four verdicts, 0.521 for Supported vs not.
- **Not-established flags:** both judges confirmed all 26.
- **Lowest confirmation:** contradicted flags (87 and 56 of 116) and diagnoses (35 and 19 of 50).
- **Items where both judges disagree with BCSV:** 28. `results/disagreement_classes.json` gives their automated
  classification, which found no implementation or retrieval errors.

## Running

The scripts expect the restricted review package and key on the study server (paths in the scripts). The statistics
tests need no data:

```bash
python -m pytest -q experiments_2026/ai_judge/tests
```
