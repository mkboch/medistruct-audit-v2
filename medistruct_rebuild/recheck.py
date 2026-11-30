"""Independent recomputation of synthetic evaluation results from SAVED predictions and SAVED labels.

This module does not call `metrics.forward_detection` / `reverse_detection`; it rebuilds confusion matrices from
the prediction files and the label files, derives the metrics, compares them with the stored summaries, and
computes note-clustered paired bootstrap differences between systems evaluated on the same notes.

  python -m medistruct_rebuild.recheck --data work/synthetic_data --split confirm --results work/synthetic_results \
      --runs "B=confirm_e4b_rules_B,CS=confirm_e4b_blind-blind_CS,C=confirm_e4b_blind-blind_C" --out experiments_2026/...
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

FWD = ["supported", "contradicted", "not_established", "ambiguous"]
FLAG = {"contradicted", "not_established", "ambiguous"}


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None


def load_labels(data: Path, split: str, natural: Path | None):
    if natural:
        d = json.loads(natural.read_text())
        lf = {(r["note_id"], r["assertion_id"]): r for r in d["forward"]}
        lr = {(r["note_id"], r["finding_id"]): r["label"] for r in d["reverse"]}
        return lf, lr
    lf = {(r["note_id"], r["assertion_id"]): r for r in map(json.loads, open(data / f"{split}_labels_forward.jsonl"))}
    lr = {(r["note_id"], r["finding_id"]): r["label"] for r in map(json.loads, open(data / f"{split}_labels_reverse.jsonl"))}
    return lf, lr


def rebuild_maps(data: Path, split: str) -> dict:
    """For prediction files written before mappings were stored: rebuild the deterministic inventory and its
    mapping onto required reference findings."""
    from .inventory import build_inventory
    from .metrics import map_inventory_to_gold
    notes = {r["note_id"]: r["text"] for r in map(json.loads, open(data / f"{split}_notes.jsonl"))}
    gold = {r["note_id"]: r for r in map(json.loads, open(data / f"{split}_gold.jsonl"))}
    out = {}
    for nid, text in notes.items():
        inv = [f for f in build_inventory(text) if f.eligible]
        elig = [x for x in gold[nid]["assertions"] if x["assertion_id"] in gold[nid]["eligible"]]
        out[nid] = map_inventory_to_gold(inv, elig)
    return out


def per_note_counts(preds: list[dict], lf: dict, lr: dict, maps: dict | None = None) -> dict:
    """Per note: forward confusion, reverse confusion (mapped to reference findings) and spurious flags."""
    out = {}
    for r in preds:
        nid = r["note_id"]
        fc = Counter()
        for x in r["forward"]:
            g = lf[(nid, x["assertion_id"])]["label"]
            fc[(g, x["label"])] += 1
        rc = Counter()
        spurious = 0
        gmap = r.get("reverse_gold_map")
        if gmap is None and maps is not None and r.get("reverse") and r["reverse"][0]["finding_id"].startswith("F"):
            gmap = maps[nid]
        mapped = {}
        for x in r["reverse"]:
            gid = gmap.get(x["finding_id"]) if gmap is not None else x["finding_id"]
            if gid is None:
                spurious += x["label"] == "missing"
            else:
                mapped[gid] = x["label"]
        for (n2, gid), g in lr.items():
            if n2 == nid:
                rc[(g, mapped.get(gid, "not_flagged"))] += 1
        out[nid] = {"f": fc, "r": rc, "spurious": spurious}
    return out


def derive(counts: list[dict]) -> dict:
    fc, rc, sp = Counter(), Counter(), 0
    for c in counts:
        fc.update(c["f"])
        rc.update(c["r"])
        sp += c["spurious"]
    tp = sum(v for (g, p), v in fc.items() if g != "supported" and p in FLAG)
    fp = sum(v for (g, p), v in fc.items() if g == "supported" and p in FLAG)
    fn = sum(v for (g, p), v in fc.items() if g != "supported" and p not in FLAG)
    ctp = fc[("contradicted", "contradicted")]
    cfp = sum(v for (g, p), v in fc.items() if g != "contradicted" and p == "contradicted")
    cfn = sum(v for (g, p), v in fc.items() if g == "contradicted" and p != "contradicted")
    unsup = sum(v for (g, p), v in fc.items() if g in ("contradicted", "not_established"))
    fs = sum(v for (g, p), v in fc.items() if g in ("contradicted", "not_established") and p == "supported")
    otp = rc[("missing", "missing")]
    ofp = sum(v for (g, p), v in rc.items() if g != "missing" and p == "missing") + sp
    ofn = sum(v for (g, p), v in rc.items() if g == "missing" and p != "missing")
    xtp = rc[("covered_incorrect_context", "covered_incorrect_context")]
    xfp = sum(v for (g, p), v in rc.items() if g != "covered_incorrect_context" and p == "covered_incorrect_context")
    xfn = sum(v for (g, p), v in rc.items() if g == "covered_incorrect_context" and p != "covered_incorrect_context")
    return {"flag": {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
                     "recall": tp / (tp + fn) if tp + fn else None, "f1": f1(tp, fp, fn)},
            "contradiction_f1": f1(ctp, cfp, cfn), "false_support_rate": fs / unsup if unsup else None,
            "omission": {"tp": otp, "fp": ofp, "fn": ofn, "precision": otp / (otp + ofp) if otp + ofp else None,
                         "recall": otp / (otp + ofn) if otp + ofn else None, "f1": f1(otp, ofp, ofn)},
            "incorrect_context_f1": f1(xtp, xfp, xfn),
            "forward_confusion": {f"{g}->{p}": v for (g, p), v in sorted(fc.items())},
            "reverse_confusion": {f"{g}->{p}": v for (g, p), v in sorted(rc.items())}, "spurious_missing_flags": sp}


def paired_diff(a: dict, b: dict, key, n_boot=2000, seed=0) -> dict:
    """Note-clustered paired bootstrap of metric(a) - metric(b) on the notes both systems evaluated."""
    ids = sorted(set(a) & set(b))
    get = lambda d, s: key(derive([d[i] for i in s]))
    point_a, point_b = get(a, ids), get(b, ids)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        x, y = get(a, s), get(b, s)
        if x is not None and y is not None:
            diffs.append(x - y)
    diffs.sort()
    lo, hi = diffs[int(0.025 * (len(diffs) - 1))], diffs[int(0.975 * (len(diffs) - 1))]
    return {"diff": point_a - point_b, "lo": lo, "hi": hi, "n_notes": len(ids), "n_boot": n_boot, "seed": seed}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs", required=True, help="name=file_stem,... (prediction files <stem>.predictions.jsonl)")
    ap.add_argument("--natural-labels", default=None)
    ap.add_argument("--pairs", default="CS-B,C-B,C-CS")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res_dir = Path(a.results)
    lf, lr = load_labels(Path(a.data), a.split, Path(a.natural_labels) if a.natural_labels else None)
    runs = dict(x.split("=") for x in a.runs.split(","))
    maps = rebuild_maps(Path(a.data), a.split)
    per, report = {}, {"split": a.split, "label_source": "natural_automatic" if a.natural_labels else "synthetic_ground_truth",
                       "systems": {}, "paired_differences": {}}
    for name, stem in runs.items():
        preds = [json.loads(l) for l in open(res_dir / f"{stem}.predictions.jsonl")]
        per[name] = per_note_counts(preds, lf, lr, maps)
        d = derive(list(per[name].values()))
        stored = json.loads((res_dir / f"{stem}.json").read_text())["metrics"]
        d["matches_stored"] = {
            "flag_f1": abs((d["flag"]["f1"] or 0) - (stored["forward"]["flag"]["f1"] or 0)) < 1e-9,
            "omission_f1": abs((d["omission"]["f1"] or 0) - (stored["reverse"]["omission_incl_spurious"]["f1"] or 0)) < 1e-9,
            "context_f1": abs((d["incorrect_context_f1"] or 0) - (stored["reverse"]["incorrect_context"]["f1"] or 0)) < 1e-9}
        report["systems"][name] = d
    for pair in a.pairs.split(","):
        x, y = pair.split("-")
        if x in per and y in per:
            report["paired_differences"][pair] = {
                "flag_f1": paired_diff(per[x], per[y], lambda d: d["flag"]["f1"]),
                "omission_f1": paired_diff(per[x], per[y], lambda d: d["omission"]["f1"]),
                "false_support_rate": paired_diff(per[x], per[y], lambda d: d["false_support_rate"])}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    for n, d in report["systems"].items():
        print(n, "flagF1", round(d["flag"]["f1"] or 0, 3), "omissionF1", round(d["omission"]["f1"] or 0, 3),
              "ctxF1", round(d["incorrect_context_f1"] or 0, 3), "matches_stored", d["matches_stored"])
    for p, d in report["paired_differences"].items():
        print(p, {k: (round(v["diff"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in d.items()})


if __name__ == "__main__":
    main()
