"""Deterministic BCSV outputs under whichever code version is on PYTHONPATH (server-local; no model calls).

Run twice -- once with the pre-correction snapshot and once with the corrected active code -- and compare with
det_compare.py. For every source it records, per note: eligible inventory findings (category, status, dose),
rule-based forward labels (system B), the selective-router decision for every assertion and every finding, rule-based
reverse labels (B), natural-error reference labels (synthetic natural runs) and synthetic extraction scores.
Per-item output is restricted (mode 600); stdout carries counts only.

usage: python det_dump.py --version orig|fixed
"""
import argparse
import gzip
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import medistruct_rebuild
from medistruct_rebuild import pilot
from medistruct_rebuild.experiments import _sentence_for, load_split, natural_labels
from medistruct_rebuild.inventory import build_inventory
from medistruct_rebuild.schema import Assertion
from medistruct_rebuild.verifier import NoteContext, _router_accepts, forward_rule, reverse_rule

HOME = Path.home() / "medistruct_rebuild"
OUT = HOME / "revision_2026" / "final_v6"
R2 = HOME / "runs" / "R2"
W = HOME / "work"
SPLITS = {"test": W / "synthetic_data", "confirm": W / "confirm_data"}
EXTRACTORS = ("ministral-3-14b", "gemma-4-12b-it")


def note_record(nid, view, assertions, natural_gold=None, raw=None):
    ctx = NoteContext.build(nid, view)
    fnd = _sentence_for([f for f in build_inventory(view) if f.eligible], view)
    rec = {"note_id": nid,
           "inv": [[f.finding_id, f.category, f.attrs.get("medication_status"), f.dose] for f in fnd],
           "fwd_B": [[a.assertion_id, *[forward_rule(a, ctx, True)[k] for k in ("label", "reason_code")]]
                     for a in assertions],
           "router_fwd": [[a.assertion_id, _router_accepts(a, ctx)] for a in assertions],
           "rev_B": [], "router_rev": []}
    for f in fnd:
        r = reverse_rule(f, assertions, use_rules=True)
        rec["rev_B"].append([f.finding_id, r["label"], r["matched"]])
        rec["router_rev"].append([f.finding_id, r["label"] == "covered_correctly" and not f.cues])
    if natural_gold is not None:
        fl, rl = natural_labels(raw, natural_gold, nid)
        rec["nat_fwd"] = sorted([k[1], v["label"], v["error_type"]] for k, v in fl.items())
        rec["nat_rev"] = sorted([k[1], v] for k, v in rl.items())
    return rec


def r2_job(nid):
    o = json.loads((R2 / "extract" / "outputs" / f"{nid}.json").read_text())
    view = (R2 / "extract" / "views" / f"{nid}.attempt{o['selected_attempt']}.txt").read_text(encoding="utf-8")
    return note_record(nid, view, [Assertion.from_dict(x) for x in o["assertions"]])


_DS = {}


def syn_job(args):
    split, ext, nid = args
    ds = _DS.setdefault(split, load_split(SPLITS[split], split))
    text = ds["notes"][nid]
    if ext == "injected":
        return note_record(nid, text, ds["extractions"].get(nid, []))
    p = W / f"{split}_extract" / f"extract_{ext}" / "outputs" / f"{nid}.json"
    raw = json.loads(p.read_text())["assertions"] if p.exists() else []
    return note_record(nid, text, [Assertion.from_dict(x) for x in raw], ds["gold"][nid], raw)


def dump(name, recs):
    p = OUT / "restricted" / f"det_{a.version}_{name}.jsonl.gz"
    with gzip.open(p, "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.chmod(p, 0o600)
    return len(recs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=("orig", "fixed"))
    ap.add_argument("--procs", type=int, default=64)
    a = ap.parse_args()
    print(json.dumps({"version": a.version, "package": medistruct_rebuild.__file__}), flush=True)
    counts = {}
    with Pool(a.procs) as pool:
        for split in SPLITS:
            ds = load_split(SPLITS[split], split)
            for ext in ("injected",) + EXTRACTORS:
                recs = pool.map(syn_job, [(split, ext, n) for n in sorted(ds["notes"])], chunksize=2)
                counts[f"{split}_{ext}"] = dump(f"{split}_{ext}", recs)
            for ext in EXTRACTORS:   # synthetic extraction scores (Table 1 inputs)
                sc = pilot.score_extraction(ds, W / f"{split}_extract" / f"extract_{ext}")
                (OUT / "outputs" / f"det_{a.version}_extraction_{split}_{ext}.json").write_text(json.dumps(sc, indent=1))
        ids = sorted(p.stem for p in (R2 / "extract" / "outputs").glob("*.json"))
        counts["R2"] = dump("R2", pool.map(r2_job, ids, chunksize=8))
    print(json.dumps(counts), flush=True)
