# Initial audit (Phase 0), 2026-11-26

## Repository state
| Item | Value |
|---|---|
| Base commit | `3baa2ef` (`main`, public) |
| Working branch | `research/bidirectional-semantic-verification` (local only; not pushed) |
| Files at base | 107 tracked files: source code, synthetic fixtures generator, synthetic run-level scores, aggregate results |
| License | none (`LICENSE-PENDING.md`) |

## What exists and is reusable
| Component | Location | Reuse |
|---|---|---|
| Historical extraction runner | `part_a_extraction/Codes/run_extract.py` | Reference only; replaced by the model-agnostic `medistruct_rebuild/extraction.py`. Its retry path computed evidence against the first-attempt view, not the retry view (documented limitation). |
| MIMIC loader (first N rows in file order) | `part_a_extraction/Codes/mimic_discharge_loader.py` | Reused unchanged to define the cohort (the historical 5,000-row input file is reused on the restricted server). |
| JSON normalisation / schema validation | `part_a_extraction/Codes/utils.py` | Legacy string schema kept for comparison; the rebuild uses an attribute-aware assertion schema. |
| Post-hoc evidence anchors | `run_extract.generate_evidence_spans` | Historical behaviour only; the rebuild asks the model for an evidence quote and locates it in the exact model-visible view. |
| Reference-set scoring | `part_a_extraction/reconstructed/gold50_micro_summary.py` | Reused (same matching rules) for exploratory Gold50 comparisons. |
| Roundtrip | `run_roundtrip_vllm.py`, `roundtrip_eval.py` | Historical; re-implemented with pinned prompts and identical decoding constraints in both extraction phases. |
| OpenClaw harness, 12 audit tools, Landlock sandbox | `part_b_agentic_audit/` | Reused unchanged except two environment overrides in `agents/run_agent.py` (audit-model config and sampling). |
| Corrected scoring v2, 28-task primary analysis | `part_b_agentic_audit/evaluation/scoring/`, `manuscript/corrected_28_tasks/` | Reused unchanged; historical Qwen-era results kept as provenance. |
| Tests | `tests/`, `part_b_agentic_audit/tests/` | Reused; new tests in `medistruct_rebuild/tests/`. |

## What is missing
- The latest manuscript source: not in the repository or found locally; only a compiled PDF of the current version was provided. A new manuscript draft is therefore written separately.
- Assertion-level semantic annotations on real notes: the only real-note reference is the non-blind 50-note set (plain item lists, no polarity, temporality or medication-status labels). It supports exploratory comparisons only.

## Environment (non-sensitive summary)
- Study server: 8 x NVIDIA H100 80GB. Six GPUs are occupied by an existing (historical, idle) model server that the team chose to keep; two GPUs are used for this rebuild, one model per GPU.
- Serving: vLLM 0.33.0 in a dedicated environment; all models bound to loopback, telemetry disabled, Hugging Face offline mode.
- Restricted data and per-note outputs stay in a private directory on the server; only allowlist-sanitised aggregates leave it.

## Governance constraints applied
- No new Qwen inference (institutional restriction communicated by a collaborator). Historical Qwen results are kept as provenance and are never relabelled.
- Replacement models: all Apache-2.0, not gated; use on MIMIC-IV-Note confirmed by the research team on 2026-11-26.
- No restricted text, note identifiers or patient-level outputs enter the hosted assistant's context.
