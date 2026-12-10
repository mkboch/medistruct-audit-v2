"""Consistency checks between the published aggregate results, the generated tables, the configuration files and
the values reported in the manuscript (version 6). Needs no restricted data.

run: python -m pytest -q experiments_2026/tests        (requires matplotlib for the regeneration test)
"""
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments_2026"
load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows_of(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# ------------------------------------------------------------------ frozen configuration (provenance)
def test_frozen_configs_unchanged():
    fz = load(EXP / "configs" / "frozen_confirm.json")["files"]
    for rel in ("experiments_2026/configs/models.json", "experiments_2026/configs/frozen_choices.json"):
        assert sha(ROOT / rel) == fz[rel], f"{rel} differs from the hash frozen before the confirmation run"


# ------------------------------------------------------------------ judge configuration
def test_judge_config_matches_script_and_runs():
    jm = load(EXP / "configs" / "judge_models.json")
    src = (EXP / "ai_judge" / "scripts" / "run_judge_rr.py").read_text(encoding="utf-8")
    models = load(EXP / "configs" / "models.json")["models"]
    g, l = jm["judges"]["gpt-oss-120b"], jm["judges"]["llama-3.3-70b-instruct"]
    assert g["revision"] == models["gpt-oss-120b"]["revision"]        # the script reads gpt-oss from models.json
    assert g["repo"] == models["gpt-oss-120b"]["repo"]
    assert f'"repo": "{l["repo"]}"' in src and f'"revision": "{l["revision"]}"' in src
    for cfg in (g, l):
        assert f'"max_model_len": {cfg["max_model_len"]}, "gpu_mem_util": {cfg["gpu_memory_utilization"]}' in src
        assert json.dumps(cfg["extra_args"]) in src
    assert re.search(r'"--max-tokens", type=int, default=%d' % jm["decoding"]["max_tokens"], src)
    assert re.search(r'"--workers", type=int, default=%d' % jm["decoding"]["concurrent_requests"], src)
    assert 'NCCL_NVLS_ENABLE"] = "0"' in src
    sc = load(EXP / "ai_judge" / "results" / "scores_rr.json")["passes"]
    for judge, seeds in jm["design"]["item_order_seeds"].items():
        for i, seed in enumerate(seeds, start=1):
            run = sc[f"{judge}|pass{i}"]["run"]
            assert run["order_seed"] == seed and run["tensor_parallel"] == 2 and run["call_failures"] == 0
    assert sha(EXP / "ai_judge" / "judge_prompt.md") == jm["design"]["judge_prompt_sha256"]


# ------------------------------------------------------------------ dose-correction reconciliation
@pytest.mark.parametrize("system", ["B", "CS", "C"])
def test_reconciliation_internally_consistent(system):
    rec = load(EXP / "dose_correction" / "results" / "reconcile_v6.json")["R2"][system]
    o, c = rec["original"], rec["corrected"]
    assert sum(o["forward_by_label"].values()) == sum(c["forward_by_label"].values()) == 243063
    assert o["forward_by_label"]["not_established"] == c["forward_by_label"]["not_established"]
    assert o["missing_per_note"] == c["missing_per_note"]
    assert sum(o["reverse_by_label"].values()) == sum(c["reverse_by_label"].values()) == 140252
    if system != "B":
        assert rec["original_matches_reported"] is True
        b = rec["bounds_corrected"]
        assert b["share_supported"][0] <= c["share"]["supported"] <= b["share_supported"][1]
        assert b["share_contradicted"][0] <= c["share"]["contradicted"] <= b["share_contradicted"][1]


def test_reconciliation_original_equals_sanitised_runs():
    rec = load(EXP / "dose_correction" / "results" / "reconcile_v6.json")["R2"]
    M = EXP / "aggregate_results" / "mimic"
    runs = {"B": load(M / "sanitized_verify_all_blind_sel.json")["systems"]["B"],
            "CS": load(M / "sanitized_verify_all_blind_sel.json")["systems"]["CS"],
            "C": load(M / "sanitized_verify_all_blind_comp.json")["systems"]["C"]}
    for s, v in runs.items():
        assert rec[s]["original"]["forward_by_label"] == v["forward"]["by_label"]
        assert rec[s]["original"]["reverse_by_label"] == v["reverse"]["by_label"]


def test_synthetic_results_unchanged_by_correction():
    rec = load(EXP / "dose_correction" / "results" / "reconcile_v6.json")
    assert len(rec["synthetic"]) == 23
    for tag, v in rec["synthetic"].items():
        assert v["metrics_identical"] and v["recomputed_original_matches_reported"], tag
        assert not any("change:" in k for k in v["changes"]), tag
    assert rec["review_items"]["n"] == 200 and rec["review_items"]["label_changed"] == 0
    det = load(EXP / "dose_correction" / "results" / "det_compare.json")
    for src, v in det.items():
        if isinstance(v, dict) and src != "R2":
            assert not any(":" in k for k in v["changes"]), src           # no deterministic change on synthetic data
            val = v["validation_orig_vs_stored"]
            assert val["B_fwd_reproduced"] == val["B_fwd_n"] and val["CS_router_fwd_reproduced"] == val["CS_router_fwd_n"]


# ------------------------------------------------------------------ regeneration of all tables
@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    pytest.importorskip("matplotlib")
    from medistruct_rebuild import report_main
    tmp = tmp_path_factory.mktemp("regen") / "experiments_2026"
    shutil.copytree(EXP, tmp, ignore=shutil.ignore_patterns("__pycache__", "tests"))
    (tmp / "tables" / "UNRELATED_KEEP.txt").write_text("not generated")
    (tmp / "figures" / "UNRELATED_KEEP.txt").write_text("not generated")
    report_main.main(["--root", str(tmp)])
    return tmp


def test_regeneration_preserves_unrelated_files(regenerated):
    assert (regenerated / "tables" / "UNRELATED_KEEP.txt").exists()
    assert (regenerated / "figures" / "UNRELATED_KEEP.txt").exists()


def test_regeneration_reproduces_committed_tables(regenerated):
    committed = sorted(p.name for p in (EXP / "tables").iterdir() if p.suffix in (".tex", ".csv", ".md"))
    for name in committed:
        new = regenerated / "tables" / name
        assert new.exists(), f"{name} is not produced by report_main"
        assert new.read_bytes() == (EXP / "tables" / name).read_bytes(), f"{name} differs after regeneration"
    produced = sorted(p.name for p in (regenerated / "tables").iterdir() if p.suffix in (".tex", ".csv"))
    assert set(produced) <= set(committed), "report_main produces tables that are not committed"


# ------------------------------------------------------------------ values reported in the manuscript (version 6)
MANUSCRIPT_TABLE8 = {   # Table 8 (label shares and reverse rates after the dose correction; cost columns as measured)
    "Lexical only (A)": ["0.588", "0.000", "0.412", "0.000", "15.03", "0.00", "0.00", "0", "0", "--", "--", "--"],
    "Lexical + rules (B)": ["0.388", "0.208", "0.404", "0.000", "13.19", "4.16", "0.00", "0", "0", "--", "--", "--"],
    "BCSV selective (CS)": ["0.645", "0.275", "0.061", "0.020", "3.50", "4.66", "0.73", "1794", "148.1", "1.56", "3.28",
                            "0.50"],
    "BCSV comprehensive (C)": ["0.620", "0.298", "0.061", "0.021", "3.52", "5.08", "1.01", "1843", "202.5", "1.05",
                               "2.72", "0.41"],
}


def test_mimic_table_matches_manuscript():
    rows = {r[0]: r[1:] for r in rows_of(EXP / "tables" / "mimic_verification.csv")[1:]}
    assert rows == MANUSCRIPT_TABLE8
    tex = (EXP / "tables" / "mimic_verification.tex").read_text(encoding="utf-8")
    assert "CS: 1,792 of 4,745; C: 1,841 of 5,177" in tex
    orig = {r[0]: r[1:3] for r in rows_of(EXP / "tables" / "mimic_verification_original.csv")[1:]}
    assert orig["BCSV selective (CS)"] == ["0.644", "0.276"]           # V5 values kept for provenance


def test_ai_judge_table_matches_manuscript():
    rows = {r[0]: r[1:] for r in rows_of(EXP / "tables" / "ai_judge.csv")[1:]}
    assert rows["gpt-oss-120b"] == ["120/150, 0.800 [0.729, 0.856]", "9/50, 0.180 [0.098, 0.308]", "0.78"]
    assert rows["Llama 3.3 70B Instruct"] == ["88/150, 0.587 [0.507, 0.662]", "4/50, 0.080 [0.032, 0.188]", "1.00"]
    tex = (EXP / "tables" / "ai_judge.tex").read_text(encoding="utf-8")
    assert "kappa = 0.544 over four verdicts (agreement 0.700); kappa = 0.521" in tex
    b = {r[0]: r[2:] for r in rows_of(EXP / "tables" / "ai_judge_breakdown.csv")[1:]}
    assert b["Not established"] == ["26, 1.000 [0.871, 1.000]", "26, 1.000 [0.871, 1.000]"]
    assert b["Contradicted"] == ["87, 0.750 [0.664, 0.820]", "56, 0.483 [0.394, 0.573]"]
    assert b["Flagged diagnosis"] == ["35, 0.700 [0.562, 0.809]", "19, 0.380 [0.259, 0.518]"]
    assert b["Supported, routed"][0].startswith("8, ") and b["Supported, bypassed"][1].startswith("1, ")
    assert b["Verdicts changed between passes"] == ["29 (kappa = 0.78)", "0 (kappa = 1.00)"]


def test_timing_table_matches_manuscript():
    rows = {r[0]: r[1:] for r in rows_of(EXP / "tables" / "timing_rerun.csv")[1:]}
    assert [rows[k][0] for k in ("C, run 1", "CS, run 1", "CS, run 2", "C, run 2")] == ["0.649", "0.659", "0.666", "0.639"]
    assert rows["CS/C (mean of pairs)"][:4] == ["1.029", "", "0.714", "0.728"]
    assert rows["CS/C (mean of pairs)"][4] == "1.16 (mean)"
    tex = (EXP / "tables" / "timing_rerun.tex").read_text(encoding="utf-8")
    assert "before the correction and were not repeated afterwards" in tex


# ------------------------------------------------------------------ discrepancies found in the version-6 cross-check
def test_timing_tokens_from_unrounded_counts():
    """Tokens are summed before rounding: C run 1 = 32,872,021 + 7,834,641 = 40.71 M (manuscript v6 Table 18 printed
    40.70, the sum of the rounded prompt and completion values)."""
    tr = load(EXP / "timing_rerun" / "results" / "timing_rerun_summary.json")
    c1 = next(r for r in tr["runs"] if r["tag"] == "C_1")
    assert round((c1["prompt_tokens"] + c1["completion_tokens"]) / 1e6, 2) == 40.71
    rows = {r[0]: r[1:] for r in rows_of(EXP / "tables" / "timing_rerun.csv")[1:]}
    assert rows["C, run 1"][3] == "40.71"


def test_judge_proportion_rounding():
    """1/16 = 0.0625 is printed as 0.062 by the generator (Python formatting, as in every other generated table);
    manuscript v6 Table 19 printed 0.063 (rounding half up)."""
    sc = load(EXP / "ai_judge" / "results" / "scores_rr.json")
    r = sc["passes"]["gpt-oss-120b|pass1"]["judge_disagreement_on_supported_by_category"]["diagnosis"]
    assert (r["k"], r["n"]) == (1, 16) and f"{r['p']:.3f}" == "0.062"
    b = {x[0]: x[2:] for x in rows_of(EXP / "tables" / "ai_judge_breakdown.csv")[1:]}
    assert b["Supported diagnosis"][0] == "1, 0.062 [0.011, 0.283]"


def test_readme_and_docs_state_timing_preceded_correction():
    for p in (ROOT / "README.md", EXP / "timing_rerun" / "README.md", ROOT / "docs" / "rebuild_2026" / "REPRODUCE.md",
              ROOT / "docs" / "rebuild_2026" / "METHODS.md"):
        t = p.read_text(encoding="utf-8")
        assert re.search(r"\**before\** the (dose-comparison )?correction", t), p.name
        assert re.search(r"\**not\** (rerun|repeated) afterwards", t), p.name
