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


MIMIC_HEADER = ["System", "Supp.", "Contr.", "Not est.", "Amb.", "Missing/note", "Wrong ctx/note", "Calls/item",
                "Failed calls", "Tokens (M)", "s/call", "GPU-h", "Ratio to extr."]
LABELS = ("supported", "contradicted", "not_established", "ambiguous")


def _shares_from_counts(by_label: dict) -> list[float]:
    n = sum(by_label.values())
    return [by_label.get(k, 0) / n for k in LABELS]


def mimic_verification_tables(sel, comp, rec, ex, T):
    """Two tables from the 5,000-note runs.

    mimic_verification_original: the labels as measured in the full-cohort runs (before the dose-comparison
    correction), from the sanitised run aggregates. Kept for provenance.
    mimic_verification: the final labels after the correction (manuscript Table 8). Label shares and reverse rates of
    B, CS and C come from dose_correction/results/reconcile_v6.json; system A does not compare doses and is unchanged.
    Cost columns are as measured in the full-cohort runs for both tables."""
    ext_h = ex["cost"]["gpu_hours_5000_notes"] if ex else None
    runs = {"A": sel, "B": sel, "CS": sel, "C": comp}

    def cost_cols(s, v):
        gh = v["wall_seconds"] / 3600
        llm = s in ("CS", "C")
        return [_fmt(v["llm_calls_per_item"], 2), str(v.get("llm_failures", 0)),
                _fmt((v.get("prompt_tokens", 0) + v.get("completion_tokens", 0)) / 1e6, 1) if llm else "0",
                _fmt(v["llm_latency"]["mean"], 2) if llm else "--", _fmt(gh, 2) if llm else "--",
                _fmt(gh / ext_h, 2) if (llm and ext_h) else "--"]

    orig_rows, final_rows, failed_fwd = [], [], {}
    for s, src in runs.items():
        v = (src or {}).get("systems", {}).get(s)
        if not v:
            continue
        fw, rv = v["forward"], v["reverse"]
        orig = [_fmt(fw["share_supported"]), _fmt(fw["share_contradicted"]), _fmt(fw["share_not_established"]),
                _fmt(fw["share_ambiguous"]), _fmt(rv["missing_per_note"], 2), _fmt(rv["incorrect_context_per_note"], 2)]
        orig_rows.append([SYS_NAME[s]] + orig + cost_cols(s, v))
        if s in ("CS", "C"):   # reverse 'ambiguous' arises only from failed calls
            failed_fwd[s] = v.get("llm_failures", 0) - rv["by_label"].get("ambiguous", 0)
        r = (rec or {}).get("R2", {}).get(s)
        if s == "A":
            final_rows.append(orig_rows[-1])
            continue
        if not r:
            continue
        o, c = r["original"], r["corrected"]
        # provenance check: the reconciliation's "original" must equal the sanitised run aggregates
        # (label counts exactly; per-note rates to the 6 decimals kept by the sanitiser)
        if o["forward_by_label"] != fw["by_label"] or o["reverse_by_label"] != rv["by_label"] or \
                abs(o["incorrect_context_per_note"] - rv["incorrect_context_per_note"]) > 5e-7:
            raise ValueError(f"reconcile_v6.json 'original' for {s} does not match the sanitised run aggregates")
        sh = _shares_from_counts(c["forward_by_label"])
        final_rows.append([SYS_NAME[s]] + [_fmt(x) for x in sh] +
                          [_fmt(c["missing_per_note"], 2), _fmt(c["incorrect_context_per_note"], 2)] + cost_cols(s, v))
        if s in failed_fwd:
            failed_fwd[s] = (failed_fwd[s], c["forward_by_label"].get("ambiguous", 0))
    write_table(orig_rows, MIMIC_HEADER, T, "mimic_verification_original",
                "Descriptive verifier outputs on the 5,000-note MIMIC-IV-Note extraction as measured in the full-cohort "
                "runs, before the dose-comparison correction (historical; superseded by Table mimic_verification). No "
                "assertion-level reference labels exist for these notes, so these proportions are not accuracy estimates.",
                ["aggregate_results/mimic/sanitized_verify_all_blind_{sel,comp}.json"])
    if len(final_rows) < 4:
        return
    amb = "; ".join(f"{s}: {failed_fwd[s][0]:,} of {failed_fwd[s][1]:,}" for s in ("CS", "C") if isinstance(failed_fwd.get(s), tuple))
    write_table(final_rows, MIMIC_HEADER, T, "mimic_verification",
                "Descriptive verifier outputs on the 5,000-note MIMIC-IV-Note extraction, with the corrected dose "
                "comparison. No assertion-level reference labels exist for these notes, so these proportions are not "
                "accuracy estimates. Supp., Contr., Not est., Amb.: share of assertions labeled supported, contradicted, "
                f"not established, ambiguous; Amb. includes assertions whose verifier call failed ({amb}), the rest being "
                "conflicting source statements. Tokens are prompt plus completion tokens. Cost columns are as measured in "
                "the full-cohort runs; GPU-hours were measured under different host load (an unrelated job ran on the "
                "neighboring GPU during the selective run only) and are not directly comparable between CS and C (see "
                "Table timing_rerun for a controlled comparison).",
                ["aggregate_results/mimic/sanitized_verify_all_blind_{sel,comp}.json (system A; cost columns)",
                 "dose_correction/results/reconcile_v6.json (R2.{B,CS,C}.corrected: label shares, reverse rates)"])


JUDGES = (("gpt-oss-120b", "gpt-oss-120b"), ("llama-3.3-70b-instruct", "Llama 3.3 70B Instruct"))


def _kp(r: dict) -> str:
    return f"{r['k']}/{r['n']}, {r['p']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def ai_judge_tables(sc, T):
    """Manuscript Table 10 and Appendix Table 19 from ai_judge/results/scores_rr.json (pass 1 primary)."""
    rows = []
    for key, name in JUDGES:
        p1 = sc["passes"][f"{key}|pass1"]
        w = sc[f"within_{key}_pass1_vs_pass2"]
        rows.append([name, _kp(p1["judge_confirmed_flags"]), _kp(p1["judge_disagreement_on_supported"]),
                     f"{w['kappa_4class']:.2f}"])
    b = sc["between_judges_pass1"]
    write_table(rows, ["Judge", "Judge-confirmed flags (n = 150)", "Disagreement on BCSV-supported (n = 50)",
                       "Repeatability kappa"], T, "ai_judge",
                "Model-based assessment of 200 real-note review items (150 flagged and 50 supported by selective BCSV). "
                "Judge-confirmed flag proportion: share of BCSV-flagged items that the judge did not call Supported. "
                "Disagreement on BCSV-supported assertions: share of BCSV-supported items that the judge did not call "
                "Supported. Pass 1 is the primary analysis; repeatability is Cohen's kappa between pass 1 and pass 2 of "
                "the same judge over the four verdicts. Brackets: Wilson 95% confidence intervals. The proportions "
                "measure agreement with model judgments, not clinical accuracy or cohort error rates.",
                ["ai_judge/results/scores_rr.json"],
                f"Between judges (pass 1): kappa = {b['kappa_4class']:.3f} over four verdicts (agreement "
                f"{b['agreement_4class']:.3f}); kappa = {b['kappa_binary']:.3f} for Supported vs not (agreement "
                f"{b['agreement_binary']:.3f}).")
    g, l = (sc["passes"][f"{k}|pass1"] for k, _ in JUDGES)
    g2, l2 = (sc["passes"][f"{k}|pass2"] for k, _ in JUDGES)
    kp = lambda r: f"{r['k']}, {r['p']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    rows = [["All flagged", "150", kp(g["judge_confirmed_flags"]), kp(l["judge_confirmed_flags"])]]
    for lab, name in (("contradicted", "Contradicted"), ("not_established", "Not established"), ("ambiguous", "Ambiguous")):
        a, c = g["judge_confirmed_flags_by_label"][lab], l["judge_confirmed_flags_by_label"][lab]
        rows.append([name, str(a["n"]), kp(a), kp(c)])
    for cat in ("symptom", "diagnosis", "medication"):
        a, c = g["judge_confirmed_flags_by_category"][cat], l["judge_confirmed_flags_by_category"][cat]
        rows.append([f"Flagged {cat}", str(a["n"]), kp(a), kp(c)])
    rows.append(["All supported", "50", kp(g["judge_disagreement_on_supported"]), kp(l["judge_disagreement_on_supported"])])
    for rt in ("routed", "bypassed"):
        a, c = g["judge_disagreement_on_supported_by_route"][rt], l["judge_disagreement_on_supported_by_route"][rt]
        rows.append([f"Supported, {rt}", str(a["n"]), kp(a), kp(c)])
    for cat in ("symptom", "diagnosis", "medication"):
        a, c = g["judge_disagreement_on_supported_by_category"][cat], l["judge_disagreement_on_supported_by_category"][cat]
        rows.append([f"Supported {cat}", str(a["n"]), kp(a), kp(c)])
    rows.append(["Pass 2: all flagged", "150", kp(g2["judge_confirmed_flags"]), kp(l2["judge_confirmed_flags"])])
    rows.append(["Pass 2: all supported", "50", kp(g2["judge_disagreement_on_supported"]),
                 kp(l2["judge_disagreement_on_supported"])])
    wg, wl = (sc[f"within_{k}_pass1_vs_pass2"] for k, _ in JUDGES)
    rows.append(["Verdicts changed between passes", "200", f"{wg['n_verdict_changed']} (kappa = {wg['kappa_4class']:.2f})",
                 f"{wl['n_verdict_changed']} (kappa = {wl['kappa_4class']:.2f})"])
    write_table(rows, ["Subset", "n", "gpt-oss-120b", "Llama 3.3 70B Instruct"], T, "ai_judge_breakdown",
                "Model-based assessment of the 200 real-note review items by BCSV label, clinical category and routing "
                "(pass 1 unless stated). Flagged rows: judge-confirmed flag proportion; supported rows: disagreement on "
                "BCSV-supported assertions. Routed: sent to the verifier model; bypassed: accepted by the selective router "
                "without a model call. Wilson 95% confidence intervals.", ["ai_judge/results/scores_rr.json"])


def timing_table(tr, sel, comp, T):
    """Controlled CS vs C timing rerun (manuscript Appendix Table 18). The four runs were made before the
    dose-comparison correction and were not repeated after it."""
    names = {"C_1": "C, run 1", "CS_1": "CS, run 1", "CS_2": "CS, run 2", "C_2": "C, run 2"}
    rows = []
    for r in tr["runs"]:
        a = r["label_agreement_with_full_cohort_run"]
        rows.append([names[r["tag"]], _fmt(r["gpu_hours"]), f"{r['calls']:,}", _fmt(r["calls_per_item"]),
                     _fmt((r["prompt_tokens"] + r["completion_tokens"]) / 1e6, 2),
                     f"{r['s_per_call_mean']:.3f} / {r['s_per_call_median']:.3f}", f"{r['failed_calls']:,}",
                     f"{a['forward']:.3f} / {a['reverse']:.3f}"])
    cmp_ = tr["comparison"]
    by = {r["tag"]: r for r in tr["runs"]}
    lat = ((by["CS_1"]["s_per_call_mean"] + by["CS_2"]["s_per_call_mean"]) /
           (by["C_1"]["s_per_call_mean"] + by["C_2"]["s_per_call_mean"]))
    rows.append(["CS/C (mean of pairs)", _fmt(cmp_["wall_ratio_mean"]), "", _fmt(1 - cmp_["calls_reduction"]),
                 _fmt(1 - cmp_["total_tok_reduction"]), f"{lat:.2f} (mean)", "", ""])
    for s, src in (("CS", sel), ("C", comp)):
        v = (src or {}).get("systems", {}).get(s)
        if v:
            rows.append([f"Full cohort, {s} (4,991 notes)", _fmt(v["wall_seconds"] / 3600, 2), f"{v['llm_calls']:,}",
                         _fmt(v["llm_calls_per_item"]), _fmt((v["prompt_tokens"] + v["completion_tokens"]) / 1e6, 1),
                         f"{v['llm_latency']['mean']:.3f} / {v['llm_latency']['median']:.3f}", f"{v['llm_failures']:,}",
                         "--"])
    write_table(rows, ["Run", "Wall-clock (h)", "Calls", "Calls/item", "Tokens (M)", "Mean / median s/call",
                       "Failed calls", "Label agreement"], T, "timing_rerun",
                "Controlled timing comparison of selective (CS) and comprehensive (C) verification on a fixed random "
                "subset of 1,000 of the 4,991 schema-valid MIMIC-IV-Note extractions (seed 2026; 77,075 items). Same GPU, "
                "model revision and server configuration, neighboring GPU idle, runs back to back in the order C, CS, CS, "
                "C after a 50-call warm-up on notes outside the subset; one GPU per run, so GPU-hours equal wall-clock "
                "hours. Label agreement: share of rerun labels equal to the full-cohort labels on the same items (forward "
                "/ reverse). These runs used the dose comparison as it was before the correction and were not repeated "
                "afterwards; the correction changes no model call except the rare routing changes reported in "
                "dose_correction/. Full-cohort rows were not made under comparable host load.",
                ["timing_rerun/results/timing_rerun_summary.json",
                 "aggregate_results/mimic/sanitized_verify_all_blind_{sel,comp}.json (full-cohort rows)"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments_2026")
    a = ap.parse_args(argv)
    root = Path(a.root)
    S, SC, RC = root / "synthetic_results", root / "synthetic_results" / "confirm", root / "synthetic_results" / "recheck"
    M, PB = root / "aggregate_results" / "mimic", root / "aggregate_results" / "part_b"
    T, F = root / "tables", root / "figures"
    for d in (T, F):   # existing files are overwritten one by one; nothing else in these directories is removed
        d.mkdir(parents=True, exist_ok=True)
    with open(T / "SOURCES.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("# Table sources (machine-readable inputs)\n\nGenerated by `python -m medistruct_rebuild.report_main "
                "--root experiments_2026`; every number is read from the files listed.\n\n")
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
    rec = load(root / "dose_correction" / "results" / "reconcile_v6.json")
    if sel or comp:
        mimic_verification_tables(sel, comp, rec, ex, T)

    # ----- model-based (AI-judge) assessment of 200 real-note review items; controlled timing rerun
    sc = load(root / "ai_judge" / "results" / "scores_rr.json")
    if sc:
        ai_judge_tables(sc, T)
    tr = load(root / "timing_rerun" / "results" / "timing_rerun_summary.json")
    if tr:
        timing_table(tr, sel, comp, T)
    rt = load(M / "sanitized_roundtrip.json")
    if rt:
        write_table([[f.capitalize(), _fmt(rt["jaccard_mention"][f]), _fmt(rt["jaccard_attribute_aware"][f])]
                     for f in ("symptoms", "diagnoses", "medications")],
                    ["Field", "Mention Jaccard", "Attribute-aware Jaccard"], T, "roundtrip",
                    f"Structured-to-text-to-structured roundtrip on a fixed 50-note subset ({rt['roundtrip_valid']} "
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
