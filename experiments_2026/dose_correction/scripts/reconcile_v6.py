"""Corrected aggregate results after the dose-parsing correction (AGGREGATES ONLY on stdout and in outputs/).

Combines (i) the stored predictions of every reported run, (ii) the deterministic re-computation under the corrected
code (det_dump/det_compare: systems A/B, router decisions, inventories, natural-error labels, extraction scores) and
(iii) the targeted re-reads (reread_v6). Corrected label of an item:
  - not a target                      -> stored label (cannot change under the correction);
  - router decision changed           -> model -> accept: supported / covered_correctly; accept -> model: fresh read;
  - target re-read reproduced         -> corrected-rule label of the re-read;
  - target not reproduced or failed   -> stored label kept (UNRESOLVED), reported as exact bounds.
Writes outputs/reconcile_v6.json; restricted/corrected_labels_R2.jsonl.gz holds the per-item corrected labels.
"""
import csv
import glob
import gzip
import json
import os
from collections import Counter
from pathlib import Path

from medistruct_rebuild.experiments import _sentence_for, evaluate, load_split, natural_labels, oracle_findings
from medistruct_rebuild.inventory import build_inventory
from medistruct_rebuild.schema import Assertion

HOME = Path.home() / "medistruct_rebuild"
OUT = HOME / "revision_2026" / "final_v6"
R2 = HOME / "runs" / "R2"
W = HOME / "work"
SR = W / "synthetic_results"
SPLITS = {"test": W / "synthetic_data", "confirm": W / "confirm_data"}
FLAG = ("contradicted", "not_established", "ambiguous")

rows = {}
for p in sorted(glob.glob(str(OUT / "restricted" / "reread_v6_*.jsonl.gz"))):
    with gzip.open(p, "rt") as f:
        for r in map(json.loads, f):
            rows[(r["run"], r["note_id"], r["kind"], r["item"])] = r


def corrected(tag, nid, kind, iid, stored_label):
    r = rows.get((tag, nid, kind, iid))
    if r is None:
        return stored_label, None
    if r["status"] == "resolved":
        return r["label_fixed_rule"], r
    return stored_label, r


def apply(tag, pred_path, batch=False):
    """Corrected copy of a run's predictions plus change/unresolved counts."""
    out, c = [], Counter()
    for line in open(pred_path):
        rec = json.loads(line)
        nid = rec["note_id"]
        for kind, key, idk in (("fwd", "forward", "assertion_id"), ("rev", "reverse", "finding_id")):
            new = []
            for x in rec[key]:
                lab, r = corrected(tag, nid, kind, x[idk], x["label"])
                if r is not None:
                    c[f"{kind}|{r['type']}|{r['status']}"] += 1
                    if r["status"] != "resolved":
                        c[f"{kind}|unresolved_stored_{x['label']}"] += 1
                if lab != x["label"]:
                    c[f"{kind}|change:{x['label']}->{lab}"] += 1
                new.append({**x, "label": lab})
            rec = {**rec, key: new}
        out.append(rec)
    return out, c


def r2_summary(preds):
    fl = Counter(x["label"] for r in preds for x in r["forward"])
    rl = Counter(x["label"] for r in preds for x in r["reverse"])
    n, nn = sum(fl.values()), len(preds)
    return {"n_assertions": n, "n_notes": nn, "forward_by_label": dict(fl),
            "share": {k: fl[k] / n for k in ("supported", "contradicted", "not_established", "ambiguous")},
            "reverse_by_label": dict(rl), "missing_per_note": rl["missing"] / nn,
            "incorrect_context_per_note": rl["covered_incorrect_context"] / nn}


def bounds(summ, c, n):
    """Exact bounds: each unresolved target may or may not change under the correction."""
    us, uc = c["fwd|unresolved_stored_supported"], c["fwd|unresolved_stored_contradicted"]
    ucc, uci = c["rev|unresolved_stored_covered_correctly"], c["rev|unresolved_stored_covered_incorrect_context"]
    fl, rl, nn = summ["forward_by_label"], summ["reverse_by_label"], summ["n_notes"]
    return {"supported_count": [fl.get("supported", 0) - us, fl.get("supported", 0) + uc],
            "contradicted_count": [fl.get("contradicted", 0) - uc, fl.get("contradicted", 0) + us],
            "share_supported": [(fl.get("supported", 0) - us) / n, (fl.get("supported", 0) + uc) / n],
            "share_contradicted": [(fl.get("contradicted", 0) - uc) / n, (fl.get("contradicted", 0) + us) / n],
            "incorrect_context_per_note": [(rl.get("covered_incorrect_context", 0) - uci) / nn,
                                           (rl.get("covered_incorrect_context", 0) + ucc) / nn],
            "unresolved": {"fwd_supported": us, "fwd_contradicted": uc, "rev_covered_correctly": ucc,
                           "rev_covered_incorrect_context": uci}}


res = {"reread_rows": len(rows),
       "reread_status": {f"{k[0]}|{k[1]}": v for k, v in Counter((r["kind"], r["status"]) for r in rows.values()).items()}}

# ------------------------------------------------------------------ MIMIC (R2)
res["R2"] = {}
corr_store = {}
for sys_, fn in (("CS", "all_CS_blind_sel.jsonl"), ("C", "all_C_blind_comp.jsonl")):
    stored = [json.loads(l) for l in open(R2 / "verify" / fn)]
    new, c = apply(f"R2_{sys_}", R2 / "verify" / fn)
    s0, s1 = r2_summary(stored), r2_summary(new)
    res["R2"][sys_] = {"original": s0, "corrected": s1, "changes": dict(sorted(c.items())),
                       "bounds_corrected": bounds(s1, c, s1["n_assertions"])}
    corr_store[sys_] = new
# B from the deterministic dumps (exact)
for ver in ("orig", "fixed"):
    with gzip.open(OUT / "restricted" / f"det_{ver}_R2.jsonl.gz", "rt") as f:
        recs = [json.loads(l) for l in f]
    preds = [{"note_id": r["note_id"], "forward": [{"label": x[1]} for x in r["fwd_B"]],
              "reverse": [{"label": x[1]} for x in r["rev_B"]]} for r in recs]
    res["R2"].setdefault("B", {})["original" if ver == "orig" else "corrected"] = r2_summary(preds)
# cross-check: original summaries equal the reported run summaries
for sys_, fn in (("CS", "summary_verify_all_blind_sel.json"), ("C", "summary_verify_all_blind_comp.json"),
                 ("B", "summary_verify_all_blind_sel.json")):
    rep = json.loads((R2 / fn).read_text())["systems"][sys_]
    o = res["R2"][sys_]["original"]
    res["R2"][sys_]["original_matches_reported"] = (
        rep["forward"]["by_label"] == o["forward_by_label"] and
        abs(rep["reverse"]["missing_per_note"] - o["missing_per_note"]) < 1e-12 and
        abs(rep["reverse"]["incorrect_context_per_note"] - o["incorrect_context_per_note"]) < 1e-12)
# per-item corrected labels (restricted)
p = OUT / "restricted" / "corrected_labels_R2.jsonl.gz"
with gzip.open(p, "wt") as f:
    for sys_, preds in corr_store.items():
        for r in preds:
            f.write(json.dumps({"system": sys_, "note_id": r["note_id"],
                                "forward": [[x["assertion_id"], x["label"]] for x in r["forward"]],
                                "reverse": [[x["finding_id"], x["label"]] for x in r["reverse"]]}) + "\n")
os.chmod(p, 0o600)

# ------------------------------------------------------------------ 200 review items (selective run)
key = list(csv.DictReader(open(HOME / "review_key_restricted" / "review_key.csv")))
cs_new = {(r["note_id"], x["assertion_id"]): x["label"] for r in corr_store["CS"] for x in r["forward"]}
ch = Counter()
for k in key:
    new = cs_new[(k["note_id"], k["assertion_id"])]
    old_flag, new_flag = k["cs_label"] in FLAG, new in FLAG
    ch["n"] += 1
    ch["label_changed"] += new != k["cs_label"]
    ch["flag_status_changed"] += old_flag != new_flag
    r = rows.get(("R2_CS", k["note_id"], "fwd", k["assertion_id"]))
    if r is not None:
        ch[f"targeted_{r['status']}"] += 1
res["review_items"] = dict(ch)

# ------------------------------------------------------------------ synthetic runs: corrected metrics
SYN = []
for sp in ("test", "confirm"):
    for s in ("CS", "C", "D"):
        SYN.append((f"{sp}_e4b_{s}", sp, "injected", False, SR / f"{sp}_e4b_blind-blind_{s}"))
    for s in ("CS", "C"):
        SYN.append((f"{sp}_ministral8b_{s}", sp, "injected", False, SR / f"{sp}_ministral-3-8b_blind-blind_{s}"))
        for ext in ("ministral-3-14b", "gemma-4-12b-it"):
            SYN.append((f"nat_{sp}_{ext}_{s}", sp, ext, False, SR / f"natural_{sp}_{ext}_{s}_gemma-4-e4b-it"))
for s in ("CS", "C"):
    SYN.append((f"test_ministral3b_{s}", "test", "injected", False, SR / f"test_ministral-3-3b_blind-blind_{s}"))
    SYN.append((f"test_e4b_{s}_oracle", "test", "injected", True, SR / f"test_e4b_blind-blind_{s}_oracle"))
SYN.append(("test_e4b_C_batch8", "test", "injected", False, SR / "test_e4b_blind-blind_C_batch8"))

DS = {sp: load_split(d, sp) for sp, d in SPLITS.items()}


def dataset(sp, ext):
    ds = DS[sp]
    if ext == "injected":
        return ds
    ex, lf, lr = {}, {}, {}
    for nid in ds["notes"]:
        p = W / f"{sp}_extract" / f"extract_{ext}" / "outputs" / f"{nid}.json"
        items = json.loads(p.read_text())["assertions"] if p.exists() else []
        ex[nid] = [Assertion.from_dict(x) for x in items]
        f, r = natural_labels(items, ds["gold"][nid], nid)
        lf.update(f)
        lr.update(r)
    return {**ds, "labels_forward": lf, "labels_reverse": lr, "extractions": ex}


def metric_view(m):
    fw, rv = m.get("forward") or {}, m.get("reverse") or {}
    return {"flag_f1": (fw.get("flag") or {}).get("f1"), "false_support": fw.get("false_support_rate"),
            "omission_f1": (rv.get("omission_incl_spurious") or rv.get("omission") or {}).get("f1"),
            "wrong_context_f1": (rv.get("incorrect_context") or {}).get("f1"),
            "flag_f1_ci": m.get("forward_flag_f1_ci")}


res["synthetic"] = {}
for tag, sp, ext, oracle, base in SYN:
    pred = Path(str(base) + ".predictions.jsonl")
    if not pred.exists():
        continue
    new, c = apply(tag, pred)
    ds = dataset(sp, ext)
    for r in new:
        text = ds["notes"][r["note_id"]]
        r["_findings"] = _sentence_for(oracle_findings(ds["gold"][r["note_id"]]) if oracle else
                                       [f for f in build_inventory(text) if f.eligible], text)
    stored = [json.loads(l) for l in open(pred)]
    for r in stored:
        text = ds["notes"][r["note_id"]]
        r["_findings"] = _sentence_for(oracle_findings(ds["gold"][r["note_id"]]) if oracle else
                                       [f for f in build_inventory(text) if f.eligible], text)
    m_old, m_new = metric_view(evaluate(ds, stored, oracle)), metric_view(evaluate(ds, new, oracle))
    rep = json.loads(Path(str(base) + ".json").read_text())
    rep_m = metric_view(rep["metrics"]) if "metrics" in rep else None
    res["synthetic"][tag] = {"changes": dict(sorted(c.items())), "metrics_identical": m_old == m_new,
                             "recomputed_original_matches_reported": (rep_m == m_old) if rep_m else None,
                             "original": {k: v for k, v in m_old.items() if k != "flag_f1_ci"},
                             "corrected": {k: v for k, v in m_new.items() if k != "flag_f1_ci"}}
(OUT / "outputs" / "reconcile_v6.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
