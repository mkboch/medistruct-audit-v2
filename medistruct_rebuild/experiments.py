"""Synthetic-data experiments (safe to run anywhere; contains no restricted data).

  python -m medistruct_rebuild.experiments data   --out experiments_2026/synthetic_data
  python -m medistruct_rebuild.experiments verify --data ... --split test --systems A,B,CS,C,D \
         --url http://127.0.0.1:8106/v1 --model ministral-3-8b --tag ministral8b --out experiments_2026/synthetic_results
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from . import metrics, synthetic
from .inventory import Finding, build_inventory
from .llm import LocalLLM
from .schema import Assertion
from .verifier import run_many


def load_split(data: Path, split: str) -> dict:
    rd = lambda n: [json.loads(l) for l in open(data / f"{split}_{n}.jsonl", encoding="utf-8")]
    notes = {r["note_id"]: r["text"] for r in rd("notes")}
    gold = {r["note_id"]: r for r in rd("gold")}
    ex = {r["note_id"]: [Assertion.from_dict(a) for a in r["assertions"]] for r in rd("extractions")}
    lf = {(r["note_id"], r["assertion_id"]): r for r in rd("labels_forward")}
    lr = {(r["note_id"], r["finding_id"]): r["label"] for r in rd("labels_reverse")}
    return {"notes": notes, "gold": gold, "extractions": ex, "labels_forward": lf, "labels_reverse": lr}


def oracle_findings(gold_rec: dict) -> list[Finding]:
    out = []
    for g in gold_rec["assertions"]:
        if g["assertion_id"] in gold_rec["eligible"]:
            attrs = {k: g[k] for k in ("polarity", "temporality", "certainty", "experiencer", "medication_status")}
            out.append(Finding(g["assertion_id"], g["category"], g["concept"], attrs, g["evidence_start"],
                               g["evidence_end"], "unknown", True, "oracle", g.get("dose", "")))
    return out


def _sentence_for(findings, view):
    from .textproc import sentences
    sents = sentences(view)
    for f in findings:
        if f.sentence_idx is None:
            for s in sents:
                if s.start <= f.start < s.end:
                    f.sentence_idx = s.idx
                    break
    return findings


def evaluate(ds: dict, results: list[dict], oracle: bool) -> dict:
    """Score forward and reverse predictions against synthetic ground truth."""
    fpred = {(r["note_id"], x["assertion_id"]): x for r in results for x in r["forward"]}
    fwd = metrics.forward_detection(ds["labels_forward"], fpred) if fpred else None
    out = {"forward": fwd}
    if any(r["reverse"] for r in results):
        rpred, spurious, inv_total, inv_elig = {}, 0, 0, 0
        for r in results:
            nid = r["note_id"]
            labels = {x["finding_id"]: x["label"] for x in r["reverse"]}
            if oracle:
                for fid, lab in labels.items():
                    rpred[(nid, fid)] = lab
                continue
            inv = r["_findings"]
            inv_total += len(inv)
            gold_elig = [g for g in ds["gold"][nid]["assertions"] if g["assertion_id"] in ds["gold"][nid]["eligible"]]
            mp = metrics.map_inventory_to_gold(inv, gold_elig)
            for f in inv:
                lab = labels.get(f.finding_id)
                if f.finding_id in mp:
                    rpred[(nid, mp[f.finding_id])] = lab
                elif lab == "missing":
                    spurious += 1
        rev = metrics.reverse_detection(ds["labels_reverse"], rpred)
        o = rev["omission"]
        rev["omission_incl_spurious"] = metrics.prf(o["tp"], o["fp"] + spurious, o["fn"])
        rev["spurious_missing_flags"] = spurious
        out["reverse"] = rev
        if not oracle:
            out["inventory"] = {"n_eligible_findings": inv_total,
                                "share_gold_eligible_mapped": 1 - (rev["share_gold_not_in_inventory"] or 0)}
    # note-clustered CIs for the main F1s
    per_note = {}
    for r in results:
        nid = r["note_id"]
        c = Counter()
        for x in r["forward"]:
            g = ds["labels_forward"][(nid, x["assertion_id"])]["label"]
            gp, pp = g != "supported", x["label"] in metrics.FLAG
            c["tp"] += gp and pp
            c["fp"] += (not gp) and pp
            c["fn"] += gp and not pp
        per_note[nid] = c
    out["forward_flag_f1_ci"] = metrics.cluster_bootstrap(per_note, metrics.pooled_f1) if per_note else None
    return out


def cost_summary(results: list[dict], wall_s: float) -> dict:
    lat = [x for r in results for x in r["cost"]["llm_latency_s"]]
    n_items = sum(len(r["forward"]) + len(r["reverse"]) for r in results)
    routes = Counter(x.get("route") for r in results for x in r["forward"] + r["reverse"])
    calls = sum(r["cost"]["llm_calls"] for r in results)
    return {"n_notes": len(results), "n_items": n_items, "wall_seconds": round(wall_s, 2),
            "llm_calls": calls, "llm_failures": sum(r["cost"]["llm_failures"] for r in results),
            "llm_retries": sum(r["cost"]["llm_retries"] for r in results),
            "llm_calls_per_item": calls / n_items if n_items else None,
            "prompt_tokens": sum(r["cost"]["prompt_tokens"] for r in results),
            "completion_tokens": sum(r["cost"]["completion_tokens"] for r in results),
            "share_items_llm": (routes["llm"] + routes["llm_failed"] + routes["llm_batch"]) / n_items if n_items else None,
            "routes": dict(routes), "llm_latency": metrics.latency_summary(lat),
            "note_seconds": metrics.latency_summary([r["cost"]["forward_s"] + r["cost"]["reverse_s"] + r["cost"]["prep_s"]
                                                     for r in results])}


def run_system(ds, system, llm, directions=("forward", "reverse"), oracle=False, workers=16, batch_size=0,
               extractions=None, mode="judge", rmode=None):
    items = []
    findings_by_note = {}
    ex_src = extractions if extractions is not None else ds["extractions"]
    for nid, text in sorted(ds["notes"].items()):
        fnd = oracle_findings(ds["gold"][nid]) if oracle else [f for f in build_inventory(text) if f.eligible]
        fnd = _sentence_for(fnd, text)
        findings_by_note[nid] = fnd
        items.append((nid, text, ex_src.get(nid, []), fnd))
    t0 = time.time()
    res = run_many(system, items, llm, workers=workers, directions=directions, batch_size=batch_size, mode=mode,
                   rmode=rmode)
    wall = time.time() - t0
    for r in res:
        r["_findings"] = findings_by_note[r["note_id"]]
        if not oracle:
            g = ds["gold"][r["note_id"]]
            elig = [x for x in g["assertions"] if x["assertion_id"] in g["eligible"]]
            r["reverse_gold_map"] = metrics.map_inventory_to_gold(r["_findings"], elig)
    return res, wall


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--out", required=True)
    d.add_argument("--n-dev", type=int, default=40)
    d.add_argument("--n-test", type=int, default=120)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--confirm", type=int, default=0, help="build ONLY a confirmation split with this many notes")
    v = sub.add_parser("verify")
    v.add_argument("--data", required=True)
    v.add_argument("--split", default="test")
    v.add_argument("--systems", default="A,B")
    v.add_argument("--url")
    v.add_argument("--model")
    v.add_argument("--tag", default="rules")
    v.add_argument("--out", required=True)
    v.add_argument("--workers", type=int, default=16)
    v.add_argument("--oracle", action="store_true")
    v.add_argument("--batch-size", type=int, default=0)
    v.add_argument("--directions", default="forward,reverse")
    v.add_argument("--mode", default="blind", choices=["judge", "hybrid", "blind"])
    v.add_argument("--rmode", default="combo", choices=["judge", "blind", "combo"])
    a = ap.parse_args(argv)
    if a.cmd == "data":
        splits = (("confirm", a.confirm),) if a.confirm else None
        print(json.dumps(synthetic.build_dataset(Path(a.out), a.n_dev, a.n_test, a.seed, splits=splits), indent=1))
        return
    ds = load_split(Path(a.data), a.split)
    llm = LocalLLM(a.url, a.model) if a.url else None
    if llm:
        llm.check()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for system in a.systems.split(","):
        res, wall = run_system(ds, system, llm, tuple(a.directions.split(",")), a.oracle, a.workers, a.batch_size,
                               mode=a.mode, rmode=a.rmode)
        mtag = f"{a.mode}-{a.rmode}" if system not in ("A", "B") else "rules"
        name = f"{a.split}_{a.tag}_{mtag}_{system}{'_oracle' if a.oracle else ''}{'_batch' + str(a.batch_size) if a.batch_size else ''}"
        rep = {"system": system, "mode": a.mode, "rmode": a.rmode, "tag": a.tag, "split": a.split, "oracle_inventory": a.oracle,
               "directions": a.directions, "batch_size": a.batch_size, "metrics": evaluate(ds, res, a.oracle),
               "cost": cost_summary(res, wall)}
        (out / f"{name}.json").write_text(json.dumps(rep, indent=1))
        with open(out / f"{name}.predictions.jsonl", "w") as f:
            for r in res:
                r = {k: v for k, v in r.items() if k != "_findings"}
                f.write(json.dumps(r) + "\n")
        fw = rep["metrics"]["forward"]
        rv = rep["metrics"].get("reverse")
        print(f"{name}:" + (f" fwd flagF1={fw['flag']['f1']:.3f} contrF1={fw['contradiction']['f1'] or 0:.3f} "
              f"falseSupport={fw['false_support_rate']:.3f}" if fw else "")
              + (f" | omissionF1={rv['omission_incl_spurious']['f1'] or 0:.3f} ctxF1={rv['incorrect_context']['f1'] or 0:.3f}" if rv else "")
              + f" | calls={rep['cost']['llm_calls']} wall={wall:.1f}s", flush=True)




# ------------------------------------------------------------------ natural extraction errors on synthetic notes
def natural_labels(extracted: list[dict], gold_rec: dict, note_id: str):
    """Automatic labels for a real extractor's output on a synthetic note (approximate: an extracted concept the
    generator did not encode, e.g. an inferred reason, is labelled not_established)."""
    from .rules import material_mismatches
    fwd, rev = {}, {}
    pairs = metrics.match_assertions(extracted, gold_rec["assertions"])
    covered = {}
    for e, g in pairs:
        if g is None:
            fwd[(note_id, e["assertion_id"])] = {"label": "not_established", "error_type": "unsupported"}
            continue
        if g.get("origin") == "gold_ambiguous":
            fwd[(note_id, e["assertion_id"])] = {"label": "ambiguous", "error_type": "conflict"}
            continue
        mm = material_mismatches(e, g, e["category"])
        fwd[(note_id, e["assertion_id"])] = {"label": "contradicted" if mm else "supported",
                                             "error_type": f"{mm[0]}_error" if mm else "none"}
        covered[g["assertion_id"]] = "covered_incorrect_context" if mm else "covered_correctly"
    for gid in gold_rec["eligible"]:
        rev[(note_id, gid)] = covered.get(gid, "missing")
    return fwd, rev


def natural_main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--extract-dir", required=True)
    ap.add_argument("--extractor", required=True)
    ap.add_argument("--systems", default="A,B,CS")
    ap.add_argument("--url")
    ap.add_argument("--model")
    ap.add_argument("--mode", default="blind")
    ap.add_argument("--rmode", default="combo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    ds = load_split(Path(a.data), a.split)
    ex, lf, lr = {}, {}, {}
    for nid in ds["notes"]:
        p = Path(a.extract_dir) / "outputs" / f"{nid}.json"
        items = json.loads(p.read_text())["assertions"] if p.exists() else []
        ex[nid] = [Assertion.from_dict(x) for x in items]
        f, r = natural_labels(items, ds["gold"][nid], nid)
        lf.update(f)
        lr.update(r)
    nds = {**ds, "labels_forward": lf, "labels_reverse": lr, "extractions": ex}
    llm = LocalLLM(a.url, a.model) if a.url else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for system in a.systems.split(","):
        res, wall = run_system(nds, system, llm if system not in ("A", "B") else None, workers=a.workers,
                               mode=a.mode, rmode=a.rmode)
        rep = {"system": system, "extractor": a.extractor, "verifier": a.model if system not in ("A", "B") else None,
               "mode": a.mode, "rmode": a.rmode, "split": a.split, "label_source": "automatic_from_synthetic_gold",
               "label_counts": {"forward": dict(Counter(v["label"] for v in lf.values())),
                                "reverse": dict(Counter(lr.values()))},
               "metrics": evaluate(nds, res, False), "cost": cost_summary(res, wall)}
        tag = f"natural_{a.split}_{a.extractor}_{system}" + (f"_{a.model}" if system not in ("A", "B") else "")
        (out / f"{tag}.json").write_text(json.dumps(rep, indent=1))
        with open(out / f"{tag}.predictions.jsonl", "w") as f:
            for r in res:
                f.write(json.dumps({k: v for k, v in r.items() if k != "_findings"}) + "\n")
        lab_p = out / f"natural_{a.split}_{a.extractor}_labels.json"
        if not lab_p.exists():
            lab_p.write_text(json.dumps({"forward": [{"note_id": k[0], "assertion_id": k[1], **v} for k, v in lf.items()],
                                         "reverse": [{"note_id": k[0], "finding_id": k[1], "label": v} for k, v in lr.items()]}))
        fw, rv = rep["metrics"]["forward"], rep["metrics"]["reverse"]
        print(f"{tag}: flagF1={fw['flag']['f1']:.3f} falseSupport={fw['false_support_rate'] or 0:.3f} "
              f"omissionF1={rv['omission_incl_spurious']['f1'] or 0:.3f} ctxF1={rv['incorrect_context']['f1'] or 0:.3f}",
              flush=True)


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] == "natural":
        natural_main(_sys.argv[2:])
    else:
        main()
