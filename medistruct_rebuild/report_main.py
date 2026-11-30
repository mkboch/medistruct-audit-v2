"""Generate all tables and figures from machine-readable results (final structure, 2026-11-29).

  python -m medistruct_rebuild.report_main --root experiments_2026
Inputs: synthetic_results/ (test), synthetic_results/confirm/, synthetic_results/recheck/,
synthetic_results/extraction*/, aggregate_results/mimic/ (uniform run R2, sanitised), aggregate_results/part_b/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .report import (PAL, SYS_NAME, _ci, _fmt, fig_architecture, fig_bars, fig_cost, fig_error_types, load,
                     write_table)

SYS_ORDER = ("A", "B", "CS", "C", "D")


def _syn(d: Path, split: str, s: str, tag: str = "e4b") -> Path:
    return d / (f"{split}_{tag}_rules_{s}.json" if s in ("A", "B") else f"{split}_{tag}_blind-blind_{s}.json")


def detection_table(S, split, T, F, name, caption, figs=True):
    rows, bars, pts, src = [], [], [], []
    for s in SYS_ORDER:
        r = load(_syn(S, split, s))
        if not r:
            continue
        src.append(_syn(S, split, s).name)
        fw, rv, c = r["metrics"]["forward"], r["metrics"]["reverse"], r["cost"]
        ci = r["metrics"]["forward_flag_f1_ci"]
        rows.append([SYS_NAME[s], _fmt(fw["flag"]["precision"]), _fmt(fw["flag"]["recall"]), _fmt(fw["flag"]["f1"]), _ci(ci),
                     _fmt(fw["false_support_rate"]), _fmt(rv["omission_incl_spurious"]["precision"]),
                     _fmt(rv["omission_incl_spurious"]["recall"]), _fmt(rv["omission_incl_spurious"]["f1"]),
                     _fmt(rv["incorrect_context"]["f1"]), _fmt(c["llm_calls_per_item"], 2),
                     _fmt((c["prompt_tokens"] + c["completion_tokens"]) / c["n_items"], 0)])
        bars.append((SYS_NAME[s], fw["flag"]["f1"], ci.get("lo"), ci.get("hi"), PAL[s]))
        pts.append((s, (c["prompt_tokens"] + c["completion_tokens"]) / c["n_items"], fw["flag"]["f1"], PAL[s]))
    if not rows:
        return
    write_table(rows, ["System", "Flag P", "Flag R", "Flag F1", "95% CI", "False support", "Omission P", "Omission R",
                       "Omission F1", "Wrong-context F1", "LLM calls/item", "Tokens/item"], T, name, caption, src,
                "Flag = assertion needs review (contradicted, not established or ambiguous). CI: 2,000 note-clustered "
                "bootstrap resamples. Verifier for C, CS, D: Gemma 4 E4B (blind reading, deterministic comparison).")
    if figs:
        fig_bars(bars, "Forward flag F1 (95% note-bootstrap CI)", F, f"fig_{name}_flag_f1")
        fig_cost(pts, F, f"fig_{name}_cost", "LLM tokens per verified item (log scale; rule systems at 1)",
                 split=split)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments_2026")
    a = ap.parse_args(argv)
    root = Path(a.root)
    S, SC, RC = root / "synthetic_results", root / "synthetic_results" / "confirm", root / "synthetic_results" / "recheck"
    M, PB = root / "aggregate_results" / "mimic", root / "aggregate_results" / "part_b"
    T, F = root / "tables", root / "figures"
    for d in (T, F):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()
    (T / "SOURCES.md").write_text("# Table sources (machine-readable inputs)\n")
    fig_architecture(F)

    detection_table(S, "test", T, F, "synthetic_test",
                    "Semantic error detection, synthetic test split (120 notes, 1,777 extracted assertions, 1,157 required findings).")
    detection_table(SC, "confirm", T, F, "synthetic_confirm",
                    "Semantic error detection, independent confirmation split (120 notes, 1,830 extracted assertions, "
                    "1,149 required findings; run once with the frozen design).")

    # error types (test and confirm)
    for split, d in (("test", S), ("confirm", SC)):
        et = {}
        for s in ("A", "B", "CS", "C"):
            r = load(_syn(d, split, s))
            if r:
                for k, v in r["metrics"]["forward"]["by_error_type"].items():
                    et.setdefault(k, {})[s] = v["rate_correct"]
        if et:
            systems = [s for s in ("A", "B", "CS", "C") if any(s in v for v in et.values())]
            write_table([[k.replace("_", " ")] + [_fmt(et[k].get(s)) for s in systems] for k in sorted(et)],
                        ["Error type"] + [SYS_NAME[s] for s in systems], T, f"error_types_{split}",
                        f"Detection rate by injected error type ({split} split; 'none' and 'synonym': correct acceptance).",
                        [f"{split}_e4b_*_{{A,B,CS,C}}.json"])
            fig_error_types(et, systems, F, f"fig_error_types_{split}")

    # paired differences (independent recheck)
    rows = []
    for fname, label in (("recheck_test.json", "Test, injected errors"), ("recheck_confirm.json", "Confirmation, injected errors"),
                         ("recheck_natural_test_ministral-3-14b.json", "Test, natural errors (Ministral 3 14B)"),
                         ("recheck_natural_confirm_ministral-3-14b.json", "Confirmation, natural errors (Ministral 3 14B)"),
                         ("recheck_natural_test_gemma-4-12b-it.json", "Test, natural errors (Gemma 4 12B)"),
                         ("recheck_natural_confirm_gemma-4-12b-it.json", "Confirmation, natural errors (Gemma 4 12B)")):
        r = load(RC / fname)
        if not r:
            continue
        for pair in ("CS-B", "C-B", "C-CS"):
            d = r["paired_differences"].get(pair)
            if d:
                fmt = lambda x: f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
                rows.append([label, pair.replace("-", " - "), fmt(d["flag_f1"]), fmt(d["false_support_rate"]),
                             fmt(d["omission_f1"])])
    if rows:
        write_table(rows, ["Evaluation", "Comparison", "Delta flag F1", "Delta false support", "Delta omission F1"], T,
                    "paired_differences", "Paired differences recomputed independently from saved predictions (95% CI from "
                    "2,000 note-clustered paired bootstrap resamples).", ["synthetic_results/recheck/*.json"])

    # verifier comparison (test and confirm)
    rows = []
    for split, d in (("test", S), ("confirm", SC)):
        for tag, name in (("e4b", "Gemma 4 E4B"), ("ministral-3-8b", "Ministral 3 8B"), ("ministral-3-3b", "Ministral 3 3B")):
            for s in ("CS", "C"):
                r = load(_syn(d, split, s, tag))
                if r:
                    fw, rv, c = r["metrics"]["forward"], r["metrics"]["reverse"], r["cost"]
                    rows.append([split, name, s, _fmt(fw["flag"]["f1"]), _ci(r["metrics"]["forward_flag_f1_ci"]),
                                 _fmt(rv["omission_incl_spurious"]["f1"]), _fmt(rv["incorrect_context"]["f1"]),
                                 _fmt(c["llm_latency"].get("median"), 3)])
    if rows:
        write_table(rows, ["Split", "Verifier", "System", "Flag F1", "95% CI", "Omission F1", "Wrong-context F1",
                           "Median s/call"], T, "verifier_comparison", "Alternative small verifiers.",
                    ["{test,confirm}_{e4b,ministral-3-8b,ministral-3-3b}_blind-blind_{CS,C}.json"])

    # extraction (test and confirm)
    rows = []
    for split, d in (("test", S / "extraction"), ("confirm", S / "extraction_confirm")):
        for m, name in (("ministral-3-14b", "Ministral 3 14B"), ("gemma-4-12b-it", "Gemma 4 12B")):
            r = load(d / f"pilot_{m}.json")
            if r and "extract_scores" in r:
                sc, att = r["extract_scores"], r["extract_scores"]["attribute_accuracy"]
                rows.append([split, name, f"{r['extract_run']['n_valid']}/{r['extract_run']['n_notes']}",
                             _fmt(sc["lexical"]["f1"]), _fmt(sc["lenient"]["f1"]), _fmt(sc["strict"]["precision"]),
                             _fmt(sc["strict"]["recall"]), _fmt(sc["strict"]["f1"]), _ci(sc["strict_f1_ci"]),
                             _fmt(att.get("polarity", {}).get("accuracy")), _fmt(att.get("medication_on_off", {}).get("accuracy"))])
    if rows:
        write_table(rows, ["Split", "Extractor", "Valid", "Lexical F1", "Lenient F1", "Strict P", "Strict R", "Strict F1",
                           "95% CI", "Polarity acc.", "Med on/off acc."], T, "synthetic_extraction",
                    "Extraction quality on synthetic notes against assertion-level ground truth (lexical: concept only; "
                    "strict: clinical attributes must also be correct).", ["synthetic_results/extraction*/pilot_*.json"])

    # natural errors (test and confirm)
    rows = []
    for split, d in (("test", S), ("confirm", SC)):
        for m in ("ministral-3-14b", "gemma-4-12b-it"):
            for s in ("A", "B", "CS", "C"):
                p = d / (f"natural_{split}_{m}_{s}.json" if s in ("A", "B") else f"natural_{split}_{m}_{s}_gemma-4-e4b-it.json")
                r = load(p)
                if r:
                    fw, rv = r["metrics"]["forward"], r["metrics"]["reverse"]
                    lc = r["label_counts"]["forward"]
                    n_err = sum(v for k, v in lc.items() if k != "supported")
                    rows.append([split, m, SYS_NAME[s], f"{n_err}/{sum(lc.values())}", _fmt(fw["flag"]["precision"]),
                                 _fmt(fw["flag"]["recall"]), _fmt(fw["flag"]["f1"]), _ci(r["metrics"]["forward_flag_f1_ci"]),
                                 _fmt(fw["false_support_rate"]), str(r["label_counts"]["reverse"].get("missing", 0))])
    if rows:
        write_table(rows, ["Split", "Extractor", "System", "Unsupported/all", "Flag P", "Flag R", "Flag F1", "95% CI",
                           "False support", "True omissions"], T, "synthetic_natural_errors",
                    "Verification of the extractors' own outputs on synthetic notes (labels derived automatically from the "
                    "synthetic ground truth).", ["synthetic_results/{,confirm/}natural_*.json"])

    # ----- MIMIC (uniform run R2; sanitised aggregates)
    st, ex = load(M / "sanitized_stats.json"), load(M / "sanitized_extract.json")
    if st and ex:
        ha = st.get("historical_style_anchors", {})
        rows = [["Notes attempted", ex["n_notes"]],
                ["Schema-valid outputs", f"{ex['n_valid']} ({100 * ex['valid_rate']:.2f}%)"],
                ["Selected attempt 1 / 2 / 3", " / ".join(str(ex["selected_attempt_counts"].get(k, 0)) for k in ("1", "2", "3"))],
                ["Assertions (outputs; receipts cross-check)", f"{st['n_assertions']} ; {st.get('assertions_per_receipts')}"],
                ["Assertions per note, median (p90; max)", f"{st['assertions_per_note']['median']} "
                                                            f"({st['assertions_per_note']['p90']}; {st['assertions_per_note']['max']})"],
                ["Exact duplicate assertions", st.get("duplicate_assertions")]]
        cap = load(M / "sanitized_extraction_cap.json")
        if cap:
            rows.append(["Notes reaching the 80-assertion cap", cap["notes_at_80_assertion_cap"]])
        rows += [[f"{c.capitalize()} assertions", st["by_category"].get(c, 0)] for c in ("symptom", "diagnosis", "medication")]
        rows += [[f"Concept verbatim in model-visible text ({c})", _fmt(st["lexical_presence_view"][c])]
                 for c in ("symptom", "diagnosis", "medication", "all")]
        rows += [["Model evidence quote located in model-visible text", _fmt(st["evidence_quote_located"]["all"])],
                 ["Historical-style post-hoc anchors: coverage capped (12/4)", _fmt(ha.get("coverage_capped"))],
                 ["Historical-style post-hoc anchors: coverage uncapped", _fmt(ha.get("coverage_uncapped"))],
                 ["Notes reaching the 12-anchor cap", ha.get("notes_at_cap")],
                 ["Extraction throughput, notes/min per H100", _fmt(ex["cost"]["notes_per_minute"], 2)],
                 ["Extraction GPU-hours per 5,000 notes", _fmt(ex["cost"]["gpu_hours_5000_notes"], 2)]]
        write_table(rows, ["Quantity", "Value"], T, "mimic_extraction",
                    "Uniform re-run of the extraction on the first 5,000 MIMIC-IV-Note discharge summaries (Ministral 3 14B; "
                    "attempt plan 9,000 / 14,000 / 12,000 output tokens for all notes).",
                    ["aggregate_results/mimic/sanitized_extract.json", "aggregate_results/mimic/sanitized_stats.json"])
    sel, comp = load(M / "sanitized_verify_all_blind_sel.json"), load(M / "sanitized_verify_all_blind_comp.json")
    if sel or comp:
        rows = []
        ext_h = ex["cost"]["gpu_hours_5000_notes"] if ex else None
        for s, src in (("A", sel), ("B", sel), ("CS", sel), ("C", comp)):
            v = (src or {}).get("systems", {}).get(s)
            if not v:
                continue
            gh = v["wall_seconds"] / 3600
            rows.append([SYS_NAME[s], _fmt(v["forward"]["share_supported"]), _fmt(v["forward"]["share_contradicted"]),
                         _fmt(v["forward"]["share_not_established"]), _fmt(v["forward"]["share_ambiguous"]),
                         _fmt(v["reverse"]["missing_per_note"], 2), _fmt(v["reverse"]["incorrect_context_per_note"], 2),
                         _fmt(v["llm_calls_per_item"], 2), str(v.get("llm_failures", 0)),
                         _fmt((v.get("prompt_tokens", 0) + v.get("completion_tokens", 0)) / 1e6, 1)
                         if s in ("CS", "C") else "0",
                         _fmt(v["llm_latency"]["mean"], 2) if s in ("CS", "C") else "--",
                         _fmt(gh, 2) if s in ("CS", "C") else "--",
                         _fmt(gh / ext_h, 2) if (s in ("CS", "C") and ext_h) else "--"])
        write_table(rows, ["System", "Supp.", "Contr.", "Not est.", "Amb.", "Missing/note",
                           "Wrong ctx/note", "Calls/item", "Failed calls", "Tokens (M)", "s/call",
                           "GPU-h", "Ratio to extr."], T,
                    "mimic_verification", "Descriptive verifier outputs on the 5,000-note MIMIC-IV-Note extraction. No "
                    "assertion-level reference labels exist for these notes, so these proportions are not accuracy estimates. Supp., Contr., Not est., Amb.: share of assertions labelled supported, contradicted, not established, ambiguous. "
                    "Tokens are prompt plus completion tokens. Wall-clock GPU-hours were measured under different host load "
                    "(an unrelated job ran on the neighbouring GPU during the selective run only) and are not directly "
                    "comparable between CS and C.",
                    ["aggregate_results/mimic/sanitized_verify_all_blind_{sel,comp}.json"])
    g = load(M / "sanitized_gold50_CS_blind.json")
    if g:
        rows = []
        for key, name in (("historical_qwen_recomputed", "Historical Qwen2.5 outputs (archived), lexical"),
                          ("new_affirmed", "New extractor, affirmed items, lexical"),
                          ("new_mention", "New extractor, all mentions, lexical"),
                          ("new_affirmed_verified", "New extractor, affirmed + BCSV filter, lexical"),
                          ("historical_qwen_normalized", "Historical Qwen2.5 outputs (archived), normalised"),
                          ("new_affirmed_normalized", "New extractor, affirmed items, normalised"),
                          ("new_mention_normalized", "New extractor, all mentions, normalised"),
                          ("reference_vs_displayed_predictions", "Reference lists vs predictions displayed to annotators")):
            if key in g:
                rows.append([name] + [f"{_fmt(g[key][f]['micro_f1'])} ({g[key][f]['n_pred']}/{g[key][f]['n_gold']})"
                                      for f in ("symptoms", "diagnoses", "medications")])
        write_table(rows, ["Output", "Symptoms F1 (pred/ref items)", "Diagnoses F1", "Medications F1"], T, "gold50",
                    "Agreement with the existing non-blind, collaborator-supplied 50-note reference set (micro-F1). Lexical: "
                    "historical matching rules; normalised: abbreviation, alias and medication base-name matching.",
                    ["aggregate_results/mimic/sanitized_gold50_CS_blind.json"])
    rt = load(M / "sanitized_roundtrip.json")
    if rt:
        write_table([[f.capitalize(), _fmt(rt["jaccard_mention"][f]), _fmt(rt["jaccard_attribute_aware"][f])]
                     for f in ("symptoms", "diagnoses", "medications")],
                    ["Field", "Mention Jaccard", "Attribute-aware Jaccard"], T, "roundtrip",
                    f"Structured-to-text-to-structured roundtrip on the 50 reference-set notes ({rt['roundtrip_valid']} "
                    "completed; identical extraction prompt and constrained decoding in both extraction phases; plain-text "
                    "regeneration).", ["aggregate_results/mimic/sanitized_roundtrip.json"])

    # ----- Part B
    pb = load(PB / "scores_summary.json")
    if pb:
        rows, bars = [], []
        names = {"A": "Checklist", "B": "Agent + tools", "D": "Agent, no tools"}
        cols = {"A": "#5B7083", "B": "#2F7D6D", "D": "#C8913E"}
        for c in ("A", "B", "D"):
            m = pb.get("conditions", {}).get(c)
            if not m:
                continue
            f1, xm = m["f1"], m["exact_match"]
            rows.append([names[c], _fmt(f1[0]), _ci({"lo": f1[1], "hi": f1[2]}), _fmt(xm[0]), _ci({"lo": xm[1], "hi": xm[2]}),
                         _fmt(m["micro_f1"]), f"{m['n_reports_submitted']}/{m['n_runs']}", _fmt(m["n_tool_calls"][0], 1)])
            bars.append((names[c], f1[0], f1[1], f1[2], cols[c]))
        write_table(rows, ["Condition", "Task F1", "95% CI", "Exact match", "95% CI", "Pooled micro-F1", "Reports/runs",
                           "Tool calls"], T, "partb_rebuild",
                    "Agentic audit rebuild on the 28 synthetic held-out tasks (audit model Gemma 4 26B-A4B; scoring v2; "
                    "95% CI: task-level bootstrap).", ["aggregate_results/part_b/scores_summary.json"])
        fig_bars(bars, "Mean task F1 (95% task-bootstrap CI)", F, "fig_partb_task_f1")
    print("tables:", sorted(p.name for p in T.glob("*.tex")))
    print("figures:", sorted(p.name for p in F.glob("*.pdf")))


if __name__ == "__main__":
    main()
