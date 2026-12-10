# Controlled timing comparison of selective (CS) and comprehensive (C) verification

The full-cohort MIMIC-IV-Note runs were not made under comparable host load: an unrelated job used the neighbouring
GPU during the CS run only. To compare wall-clock time fairly, both routing policies were re-run on a fixed random
subset under identical load.

## Design

- **Subset:** 1,000 of the 4,991 schema-valid extractions, drawn with `random.Random(2026).sample` over the sorted
  note IDs (`make_subset.py`). The ID list stays on the study server.
- **Items:** all assertions and eligible inventory findings of the subset notes (77,075 items).
- **Code path:** the same as the reported runs (`timing_verify.py`, through `medistruct_rebuild.restricted` and
  `verifier.run_many`): blind forward and reverse reading, 32 client workers, Gemma 4 E4B at the pinned revision with
  the same server flags.
- **Load control:**
  - one GPU, with runs back to back in the order C, CS, CS, C;
  - the neighbouring GPU was required to be idle and was monitored every 60 s;
  - a 50-call warm-up on notes outside the subset ran after each server start and was excluded from timing.

## Results (`results/timing_rerun_summary.json`)

| Run | Wall-clock (h) | Calls | Tokens (M) | Mean s/call |
|---|---|---|---|---|
| C, run 1 | 0.649 | 77,807 | 40.71 | 0.884 |
| CS, run 1 | 0.659 | 55,576 | 29.59 | 1.014 |
| CS, run 2 | 0.666 | 55,604 | 29.62 | 1.017 |
| C, run 2 | 0.639 | 77,804 | 40.68 | 0.865 |

- **Wall-clock:** CS/C ratio 1.016 and 1.043 (mean 1.029), so selective routing was not faster.
- **Calls and tokens:** selective routing used 28.6% fewer calls and 27.2% fewer tokens.
- **Latency:** mean latency per call was 16% higher under selective routing.
- **Where the saving lies:** in model calls and tokens, not in elapsed GPU time, at this hardware and concurrency.

**Order of events:** these runs were made before the dose-comparison correction described in `../dose_correction/` and were not rerun afterwards. They used the pre-correction comparison. The
correction does not alter any model call except the rare routing changes reported there.
