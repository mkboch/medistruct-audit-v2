# Dose-comparison correction and its effect on the reported results

## The defect and the correction

The original `rules.dose_value` had two defects:
- **Comma-separated numbers:** it could start matching inside a number, so "1,000 mg" was read as "0 mg" (and "1,000 mg" equalled "2,000 mg").
- **Units:** it compared raw units, so "1 g" and "1000 mg" counted as different doses.

The corrected code (`medistruct_rebuild/rules.py`: `dose_value`, `dose_canonical`, `same_dose`) does three things:
- parses thousands separators;
- converts g and mcg to mg before comparison;
- applies the same comparison to the admission-versus-discharge dose check in `inventory.py`.

All other attribute rules are unchanged. Regression tests are in `medistruct_rebuild/tests/test_dose.py`.

The synthetic confirmation split was executed with the code recorded in `experiments_2026/configs/frozen_confirm.json`, before the correction. That manifest is kept unchanged as the historical record. The analysis below shows that the correction changes no confirmation result.

## How the effect was measured (study server; per-item data stay there)

1. **Deterministic outputs** (`det_dump.py`, `det_compare.py`). The scripts recompute the following, once with the pre-correction code snapshot and once with the corrected code:
   - inventories;
   - rule-based labels (system B);
   - selective-router decisions;
   - natural-error reference labels;
   - synthetic extraction scores.

   The pre-correction pass reproduces every stored B label and router decision exactly (`results/det_compare.json`).
2. **Model-dependent decisions** (`reread_v6.py`). The verifier's read dose was not stored, so every model-routed medication item whose label could depend on the dose was re-read. The re-read used the identical prompt, model revision, decoding and server settings of the reported runs. The items were:
   - **forward:** stored label supported, or reason `dose_mismatch`;
   - **reverse:** covered findings with a dosed matched assertion;
   - **router:** items whose router decision changes.

   Each reply was decided under both the old and the corrected rule. The corrected label is used only when the re-read reproduces the stored record. Otherwise the stored label is kept and counted as unresolved.

   Calls issued: 174,433 in total (Gemma 4 E4B 171,947; Ministral 3 8B 1,360; Ministral 3 3B 1,126), with 6 failed calls (`results/reread_summary.json`).
3. **Aggregation** (`reconcile_v6.py` -> `results/reconcile_v6.json`).

## Results

**Synthetic data: unchanged.** The deterministic outputs are identical, and the 23 reported verification runs show no label change:
- 12,394 re-read items reproduced their stored reading, and none of them changed label;
- 130 items were not reproduced and keep their stored labels;
- every recomputed metric equals the reported value.

**200 real-note review items: unchanged.** No label changed, and the composition stays 150 flagged / 50 supported.

**MIMIC-IV-Note, 5,000 notes:**

| System | Supported | Contradicted | Wrong-context / note | Unresolved (kept) |
|---|---|---|---|---|
| CS, before | 156,613 (0.644) | 66,984 (0.276) | 4.70 | |
| CS, corrected | 156,695 (0.645) | 66,903 (0.275) | 4.66 | 347 forward, 531 reverse |
| C, before | 150,672 (0.620) | 72,485 (0.298) | 5.12 | |
| C, corrected | 150,761 (0.620) | 72,396 (0.298) | 5.08 | 733 forward, 571 reverse |
| B, before | 94,166 (0.387) | 50,606 (0.208) | 4.17 | |
| B, corrected (exact) | 94,232 (0.388) | 50,540 (0.208) | 4.16 | none (deterministic) |

**Bounds over every resolution of the unresolved items:**
- **CS:** supported 0.643–0.645, contradicted 0.275–0.276, wrong context 4.60–4.71 per note.
- **C:** supported 0.617–0.620, contradicted 0.298–0.301, wrong context 5.03–5.14 per note.

**Not affected by the correction:**
- not-established and missing counts;
- the cost measurements of the full-cohort runs.

**Ambiguous labels.** Both the corrected and the original counts include failed verifier calls:
- **CS:** 1,792 of 4,745 corrected (4,746 originally);
- **C:** 1,841 of 5,177.
