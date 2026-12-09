# Table sources (machine-readable inputs)
- `synthetic_test`: `test_e4b_rules_A.json`, `test_e4b_rules_B.json`, `test_e4b_blind-blind_CS.json`, `test_e4b_blind-blind_C.json`, `test_e4b_blind-blind_D.json`
- `synthetic_confirm`: `confirm_e4b_rules_A.json`, `confirm_e4b_rules_B.json`, `confirm_e4b_blind-blind_CS.json`, `confirm_e4b_blind-blind_C.json`, `confirm_e4b_blind-blind_D.json`
- `error_types_test`: `test_e4b_*_{A,B,CS,C}.json`
- `error_types_confirm`: `confirm_e4b_*_{A,B,CS,C}.json`
- `paired_differences`: `synthetic_results/recheck/*.json`
- `verifier_comparison`: `{test,confirm}_{e4b,ministral-3-8b,ministral-3-3b}_blind-blind_{CS,C}.json`
- `synthetic_extraction`: `synthetic_results/extraction*/pilot_*.json`
- `synthetic_natural_errors`: `synthetic_results/{,confirm/}natural_*.json`
- `mimic_extraction`: `aggregate_results/mimic/sanitized_extract.json`, `aggregate_results/mimic/sanitized_stats.json`
- `mimic_verification`: `aggregate_results/mimic/sanitized_verify_all_blind_{sel,comp}.json`
- `roundtrip`: `aggregate_results/mimic/sanitized_roundtrip.json`
- `partb_rebuild`: `aggregate_results/part_b/scores_summary.json`

**Note on `mimic_verification`.** This table is generated from the sanitised aggregates of the original full-cohort runs, which used the dose comparison as it was before the correction. The labels after the correction, with exact bounds, are in `experiments_2026/dose_correction/results/reconcile_v6.json`. They are summarised in `experiments_2026/dose_correction/README.md` and used in manuscript version 6.
