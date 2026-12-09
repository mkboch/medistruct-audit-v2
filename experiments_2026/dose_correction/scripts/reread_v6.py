"""Targeted re-execution of the verifier calls whose decision can depend on the dose correction (server-local).

Stored verifier records keep the attributes the model read but not the dose it read, so the corrected decision for a
model-routed medication item cannot be computed from saved outputs. For every reported LLM verification run this
script re-issues the identical verifier call (same prompt builder, schema, decoding, model revision and server flags)
for the items whose label can change under the correction:

  forward  route llm, medication, asserted dose stated, stored label supported or reason dose_mismatch
           (a non-dose mismatch keeps an item contradicted under either rule);
  reverse  route llm, medication finding, stored label covered_correctly / covered_incorrect_context, and at least
           one matched assertion states a dose;
  router   CS items whose selective-router decision differs between the pre-correction and corrected code
           (accept -> model: fresh call; model -> accept: deterministic acceptance, no call).

Each reply is decided twice from the same captured output: with the pre-correction comparison and with the corrected
one. An item is RESOLVED when the re-read reproduces the stored record (forward: identical read attributes and the
stored label under the pre-correction rule; reverse: stored label and matched assertions under the pre-correction
rule); its corrected label is then the corrected-rule decision. Unresolved items keep their stored label and are
counted separately so that exact bounds can be reported. Per-item results stay in restricted/ (mode 600); stdout
carries counts only.

usage: python reread_v6.py --model gemma-4-e4b-it --gpu 7 --port 8160 [--dry]
"""
import argparse
import gzip
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from medistruct_rebuild import restricted, verifier
from medistruct_rebuild.experiments import _sentence_for, load_split, oracle_findings
from medistruct_rebuild.inventory import build_inventory
from medistruct_rebuild.llm import LocalLLM, Usage
from medistruct_rebuild.rules import dose_canonical, material_mismatches
from medistruct_rebuild.schema import Assertion
from medistruct_rebuild.verifier import ATTR_KEYS, NoteContext, forward_read, reverse_read

HOME = Path.home() / "medistruct_rebuild"
OUT = HOME / "revision_2026" / "final_v6"
R2 = HOME / "runs" / "R2"
W = HOME / "work"
SR = W / "synthetic_results"
SPLITS = {"test": W / "synthetic_data", "confirm": W / "confirm_data"}

# ------------------------------------------------------------------ pre-correction comparison (frozen copy)
_OLD = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|units?|ml|meq)\b", re.IGNORECASE)


def old_dose_value(s):
    m = _OLD.search(s or "")
    return f"{float(m.group(1)):g} {m.group(2).lower().rstrip('s')}" if m else ""


def mm_orig(a, r, cat):
    """Pre-correction material_mismatches: identical non-dose rules (dose was the last check), old dose parser."""
    out = material_mismatches({**a, "dose": ""}, {**r, "dose": ""}, cat)
    if cat == "medication":
        da, dr = old_dose_value(a.get("dose", "")), old_dose_value(r.get("dose", ""))
        if da and dr and da != dr:
            out.append("dose")
    return out


def has_dose(s):
    return bool(old_dose_value(s) or dose_canonical(s))


# ------------------------------------------------------------------ runs
def runs():
    R = []
    for sys_ in ("CS", "C"):
        R.append(dict(tag=f"R2_{sys_}", model="gemma-4-e4b-it", system=sys_, src=("R2",),
                      pred=R2 / "verify" / f"all_{sys_}_blind_{'sel' if sys_ == 'CS' else 'comp'}.jsonl"))
    for sp in ("test", "confirm"):
        for sys_ in ("CS", "C", "D"):
            R.append(dict(tag=f"{sp}_e4b_{sys_}", model="gemma-4-e4b-it", system=sys_, src=("syn", sp, "injected"),
                          pred=SR / f"{sp}_e4b_blind-blind_{sys_}.predictions.jsonl"))
        for ext in ("ministral-3-14b", "gemma-4-12b-it"):
            for sys_ in ("CS", "C"):
                R.append(dict(tag=f"nat_{sp}_{ext}_{sys_}", model="gemma-4-e4b-it", system=sys_,
                              src=("syn", sp, ext), pred=SR / f"natural_{sp}_{ext}_{sys_}_gemma-4-e4b-it.predictions.jsonl"))
        for sys_ in ("CS", "C"):
            R.append(dict(tag=f"{sp}_ministral8b_{sys_}", model="ministral-3-8b", system=sys_,
                          src=("syn", sp, "injected"), pred=SR / f"{sp}_ministral-3-8b_blind-blind_{sys_}.predictions.jsonl"))
    for sys_ in ("CS", "C"):
        R.append(dict(tag=f"test_ministral3b_{sys_}", model="ministral-3-3b", system=sys_, src=("syn", "test", "injected"),
                      pred=SR / f"test_ministral-3-3b_blind-blind_{sys_}.predictions.jsonl"))
        R.append(dict(tag=f"test_e4b_{sys_}_oracle", model="gemma-4-e4b-it", system=sys_, src=("oracle", "test", "injected"),
                      pred=SR / f"test_e4b_blind-blind_{sys_}_oracle.predictions.jsonl"))
    R.append(dict(tag="test_e4b_C_batch8", model="gemma-4-e4b-it", system="C", src=("syn", "test", "injected"),
                  pred=SR / "test_e4b_blind-blind_C_batch8.predictions.jsonl", batch=True))
    return [r for r in R if r["pred"].exists()]


_DS = {}


def note_inputs(src, nid):
    """(view, assertions, findings) exactly as the reported run built them, under the active (corrected) code."""
    if src[0] == "R2":
        o = json.loads((R2 / "extract" / "outputs" / f"{nid}.json").read_text())
        view = (R2 / "extract" / "views" / f"{nid}.attempt{o['selected_attempt']}.txt").read_text(encoding="utf-8")
        ex = [Assertion.from_dict(x) for x in o["assertions"]]
        return view, ex, [f for f in build_inventory(view) if f.eligible]
    kind, sp, ext = src
    ds = _DS.setdefault(sp, load_split(SPLITS[sp], sp))
    text = ds["notes"][nid]
    if ext == "injected":
        ex = ds["extractions"].get(nid, [])
    else:
        p = W / f"{sp}_extract" / f"extract_{ext}" / "outputs" / f"{nid}.json"
        ex = [Assertion.from_dict(x) for x in json.loads(p.read_text())["assertions"]] if p.exists() else []
    fnd = oracle_findings(ds["gold"][nid]) if kind == "oracle" else [f for f in build_inventory(text) if f.eligible]
    return text, ex, _sentence_for(fnd, text)


# ------------------------------------------------------------------ capture / replay LLMs
class Capture:
    def __init__(self, llm):
        self.llm, self.local = llm, threading.local()

    def chat_json(self, *a, **k):
        self.local.out = None
        out = self.llm.chat_json(*a, **k)
        self.local.out = out
        return out


class Replay:
    def __init__(self, out):
        self.out = out

    def chat_json(self, *a, **k):
        return self.out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--port", type=int, default=8160)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sfx = f"_shard{a.shard}of{a.nshards}" if a.nshards > 1 else ""
    ctx_cache, lock = {}, threading.Lock()

    def ctx_for(R, nid):
        k = (R["src"], nid)
        with lock:
            if k not in ctx_cache:
                view, ex, fnd = note_inputs(R["src"], nid)
                ctx_cache[k] = (NoteContext.build(nid, view), {e.assertion_id: e for e in ex}, ex,
                                {f.finding_id: f for f in fnd})
        return ctx_cache[k]

    targets, plan = [], Counter()
    for R in runs():
        if R["model"] != a.model:
            continue
        for line in open(R["pred"]):
            r = json.loads(line)
            nid = r["note_id"]
            ctx, exd, ex, fd = ctx_for(R, nid)
            need = ([] if R.get("batch") else [("fwd", x) for x in r["forward"]]) + [("rev", x) for x in r["reverse"]]
            for kind, x in need:
                if kind == "fwd":
                    e = exd[x["assertion_id"]]
                    # stored route = pre-correction router decision; recompute it with the corrected code
                    flip = (R["system"] == "CS" and e.category == "medication" and
                            verifier._router_accepts(e, ctx) != (x["route"] == "router_accept"))
                    if flip:
                        t = "router_to_llm" if x["route"] == "router_accept" else "router_to_accept"
                    elif (x["route"] == "llm" and e.category == "medication" and has_dose(e.dose)
                          and (x["label"] == "supported" or x.get("reason_code") == "dose_mismatch")):
                        t = "fwd"
                    else:
                        continue
                    targets.append((R, nid, "fwd", e.assertion_id, t, x))
                else:
                    f = fd[x["finding_id"]]
                    flip = False
                    if R["system"] == "CS" and f.category == "medication":
                        rr = verifier.reverse_rule(f, ex, use_rules=True)
                        flip = (rr["label"] == "covered_correctly" and not f.cues) != (x["route"] == "router_accept")
                    if flip:
                        t = "router_to_llm" if x["route"] == "router_accept" else "router_to_accept"
                    elif (x["route"] == "llm" and f.category == "medication" and
                          x["label"] in ("covered_correctly", "covered_incorrect_context") and
                          any(has_dose(exd[m].dose) for m in x.get("matched", []) if m in exd)):
                        t = "rev"
                    else:
                        continue
                    targets.append((R, nid, "rev", f.finding_id, t, x))
                plan[f"{R['tag']}|{t}"] += 1
    print(json.dumps({"model": a.model, "targets": len(targets), "plan": dict(sorted(plan.items()))}), flush=True)
    if a.dry:
        return
    calls = [t for t in targets if t[4] != "router_to_accept"][a.shard::a.nshards]
    if a.shard != 0:   # deterministic acceptances are recorded once, by shard 0
        targets = [t for t in targets if t[4] != "router_to_accept"]

    srv = restricted._server(a.model, a.gpu, a.port, OUT, f"reread_v6_{a.model}{sfx}")
    (OUT / "logs").mkdir(exist_ok=True)
    srv.start()
    usage = Usage()
    try:
        llm = LocalLLM(f"http://127.0.0.1:{a.port}/v1", a.model, timeout=600)
        llm.check()
        cap = Capture(llm)

        def run(t):
            R, nid, kind, iid, typ, x = t
            ctx, exd, ex, fd = ctx_for(R, nid)
            u = Usage()
            if kind == "fwd":
                rec = forward_read(exd[iid], ctx, cap, u, 4, R["system"] == "D")
            else:
                rec = reverse_read(fd[iid], ex, ctx, cap, u)
            return t, rec, cap.local.out if rec.get("route") != "llm_failed" else None, u

        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as pool:
            done = list(pool.map(run, calls))
        wall = time.time() - t0
    finally:
        srv.stop()
    # decisions from the captured replies: corrected rule (active code) and pre-correction rule (patched, serial)
    rows, agg = [], Counter()
    for t, rec, out, u in done:
        usage.calls += u.calls
        usage.failures += u.failures
        usage.prompt_tokens += u.prompt_tokens
        usage.completion_tokens += u.completion_tokens
        R, nid, kind, iid, typ, x = t
        ctx, exd, ex, fd = ctx_for(R, nid)
        row = {"run": R["tag"], "note_id": nid, "kind": kind, "item": iid, "type": typ, "stored_label": x["label"],
               "stored_route": x["route"]}
        if out is None:
            row.update(status="failed")
        else:
            if kind == "fwd":
                fixed = forward_read(exd[iid], ctx, Replay(out), Usage(), 4, R["system"] == "D")
                verifier.material_mismatches = mm_orig
                orig = forward_read(exd[iid], ctx, Replay(out), Usage(), 4, R["system"] == "D")
                verifier.material_mismatches = material_mismatches
                same_attrs = all(out[k] == x.get("pred_attrs", {}).get(k) for k in ATTR_KEYS)
                reproduced = typ == "fwd" and same_attrs and orig["label"] == x["label"]
            else:
                fixed = reverse_read(fd[iid], ex, ctx, Replay(out), Usage())
                verifier.material_mismatches = mm_orig
                orig = reverse_read(fd[iid], ex, ctx, Replay(out), Usage())
                verifier.material_mismatches = material_mismatches
                reproduced = typ == "rev" and orig["label"] == x["label"] and orig["matched"] == x.get("matched")
            row.update(status="resolved" if (reproduced or typ == "router_to_llm") else "unresolved",
                       label_orig_rule=orig["label"], label_fixed_rule=fixed["label"],
                       reason_fixed=fixed.get("reason_code"))
        rows.append(row)
    for t in targets:
        if t[4] == "router_to_accept":
            R, nid, kind, iid, typ, x = t
            rows.append({"run": R["tag"], "note_id": nid, "kind": kind, "item": iid, "type": typ,
                         "stored_label": x["label"], "stored_route": x["route"], "status": "resolved",
                         "label_fixed_rule": "supported" if kind == "fwd" else "covered_correctly"})
    for r in rows:
        k = f"{r['run']}|{r['kind']}|{r['type']}"
        agg[k + "|n"] += 1
        agg[k + "|" + r["status"]] += 1
        if r["status"] == "resolved" and r["label_fixed_rule"] != r["stored_label"]:
            agg[f"{k}|change:{r['stored_label']}->{r['label_fixed_rule']}"] += 1
        if r["status"] == "unresolved" and r["label_fixed_rule"] != r["label_orig_rule"]:
            agg[f"{k}|unresolved_reread_would_change"] += 1
    p = OUT / "restricted" / f"reread_v6_{a.model}{sfx}.jsonl.gz"
    with gzip.open(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.chmod(p, 0o600)
    summary = {"model": a.model, "targets": len(targets), "calls_issued": len(calls), "wall_seconds": round(wall, 1),
               "server_load_seconds": srv.load_seconds, "llm_calls": usage.calls, "llm_failures": usage.failures,
               "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
               "server_cmd": srv.cmd[1:], "counts": dict(sorted(agg.items()))}
    (OUT / "outputs" / f"reread_v6_{a.model}{sfx}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "server_cmd"}, indent=1))


if __name__ == "__main__":
    main()
