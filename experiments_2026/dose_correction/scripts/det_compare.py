"""Compare deterministic outputs of the pre-correction and corrected code (AGGREGATES ONLY on stdout).

Also validates the pre-correction dump against the stored predictions of the reported runs (system B labels and the
CS router decisions must be reproduced exactly), so that differences can be attributed to the correction alone.
Writes outputs/det_compare.json and restricted/det_changes.json (item keys of every changed decision; server only).
"""
import gzip
import json
import os
from collections import Counter
from pathlib import Path

HOME = Path.home() / "medistruct_rebuild"
OUT = HOME / "revision_2026" / "final_v6"
R2 = HOME / "runs" / "R2"
SR = HOME / "work" / "synthetic_results"

SOURCES = ["test_injected", "test_ministral-3-14b", "test_gemma-4-12b-it", "confirm_injected",
           "confirm_ministral-3-14b", "confirm_gemma-4-12b-it", "R2"]
# stored predictions used for validation: source -> {system: file}
STORED = {"R2": {"B": R2 / "verify" / "all_B_blind_sel.jsonl", "CS": R2 / "verify" / "all_CS_blind_sel.jsonl"}}
for sp in ("test", "confirm"):
    STORED[f"{sp}_injected"] = {"B": SR / f"{sp}_e4b_rules_B.predictions.jsonl",
                                "CS": SR / f"{sp}_e4b_blind-blind_CS.predictions.jsonl"}
    for ext in ("ministral-3-14b", "gemma-4-12b-it"):
        STORED[f"{sp}_{ext}"] = {"B": SR / f"natural_{sp}_{ext}_B.predictions.jsonl",
                                 "CS": SR / f"natural_{sp}_{ext}_CS_gemma-4-e4b-it.predictions.jsonl"}


def load(version, src):
    with gzip.open(OUT / "restricted" / f"det_{version}_{src}.jsonl.gz", "rt") as f:
        return {r["note_id"]: r for r in map(json.loads, f)}


def stored(path):
    return {r["note_id"]: r for r in map(json.loads, open(path))} if path.exists() else None


res, changes = {}, {}
for src in SOURCES:
    o, x = load("orig", src), load("fixed", src)
    c, ch = Counter(), []
    for nid in o:
        a, b = o[nid], x[nid]
        c["notes"] += 1
        ia, ib = {r[0]: r for r in a["inv"]}, {r[0]: r for r in b["inv"]}
        c["findings"] += len(ia)
        c["findings_set_differs"] += set(ia) != set(ib)
        for fid in ia:
            if fid in ib and ia[fid] != ib[fid]:
                c["inv_med_dose_string_changed"] += ia[fid][3] != ib[fid][3]
                if ia[fid][2] != ib[fid][2]:
                    c[f"inv_status:{ia[fid][2]}->{ib[fid][2]}"] += 1
        for key, n in (("fwd_B", 1), ("rev_B", 1)):
            for ra, rb in zip(a[key], b[key]):
                c[f"{key}_items"] += 1
                if ra[n] != rb[n]:
                    c[f"{key}:{ra[n]}->{rb[n]}"] += 1
                    ch.append([nid, key, ra[0], ra[n], rb[n]])
        for key in ("router_fwd", "router_rev"):
            for ra, rb in zip(a[key], b[key]):
                if ra[1] != rb[1]:
                    c[f"{key}:{ra[1]}->{rb[1]}"] += 1
                    ch.append([nid, key, ra[0], ra[1], rb[1]])
        for key in ("nat_fwd", "nat_rev"):
            if key in a:
                for ra, rb in zip(a[key], b[key]):
                    if ra != rb:
                        c[f"{key}:{ra[1]}->{rb[1]}"] += 1
                        ch.append([nid, key, ra[0], ra[1], rb[1]])
    # validation of the pre-correction dump against stored predictions
    v = Counter()
    for system, path in STORED.get(src, {}).items():
        st = stored(path)
        if st is None:
            v[f"{system}_file_missing"] += 1
            continue
        for nid, r in st.items():
            if system == "B":
                for (aid, lab, rc), s in zip(o[nid]["fwd_B"], r["forward"]):
                    v["B_fwd_n"] += 1
                    v["B_fwd_reproduced"] += (aid == s["assertion_id"] and lab == s["label"] and rc == s["reason_code"])
                for (fid, lab, m), s in zip(o[nid]["rev_B"], r["reverse"]):
                    v["B_rev_n"] += 1
                    v["B_rev_reproduced"] += (fid == s["finding_id"] and lab == s["label"])
            else:
                for (aid, acc), s in zip(o[nid]["router_fwd"], r["forward"]):
                    v["CS_router_fwd_n"] += 1
                    v["CS_router_fwd_reproduced"] += (aid == s["assertion_id"] and acc == (s["route"] == "router_accept"))
                for (fid, acc), s in zip(o[nid]["router_rev"], r["reverse"]):
                    v["CS_router_rev_n"] += 1
                    v["CS_router_rev_reproduced"] += (fid == s["finding_id"] and acc == (s["route"] == "router_accept"))
    res[src] = {"changes": dict(sorted(c.items())), "validation_orig_vs_stored": dict(sorted(v.items()))}
    changes[src] = ch
for sp in ("test", "confirm"):
    for ext in ("ministral-3-14b", "gemma-4-12b-it"):
        a = json.loads((OUT / "outputs" / f"det_orig_extraction_{sp}_{ext}.json").read_text())
        b = json.loads((OUT / "outputs" / f"det_fixed_extraction_{sp}_{ext}.json").read_text())
        res[f"extraction_scores_{sp}_{ext}_identical"] = a == b
(OUT / "outputs" / "det_compare.json").write_text(json.dumps(res, indent=1))
p = OUT / "restricted" / "det_changes.json"
p.write_text(json.dumps(changes))
os.chmod(p, 0o600)
print(json.dumps(res, indent=1))
