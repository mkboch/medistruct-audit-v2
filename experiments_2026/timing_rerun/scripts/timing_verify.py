"""Task 3: timing rerun of selective (CS) or comprehensive (C) verification on a fixed subset of the R2 extraction.

Same code path as the reported run (restricted._server / _load_outputs / _selected_view / build_inventory /
verifier.run_many, mode=blind, rmode=blind, workers=32, model gemma-4-e4b-it at the revision in models.json), but:
  - only the notes listed in --ids (first --limit of them if given) are verified;
  - writes ONLY under revision_2026/timing/<tag>/ (the R2 extraction is linked read-only; nothing in runs/ is written);
  - warm-up of 50 forward reads after server start on notes OUTSIDE the subset, excluded from timing and outputs;
  - nvidia-smi logged every 60 s for both GPUs; aborts if the neighbouring GPU is not idle before or during the run.
Prints aggregates only.

usage: python timing_verify.py --system C|CS --ids revision_2026/restricted/subset1000_ids.txt --tag C_1 [--limit 50]
"""
import _thread
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from medistruct_rebuild import restricted
from medistruct_rebuild.inventory import build_inventory
from medistruct_rebuild.llm import LocalLLM, Usage
from medistruct_rebuild.schema import Assertion
from medistruct_rebuild.verifier import NoteContext, forward_read, run_many

HOME = Path.home() / "medistruct_rebuild"
R2 = HOME / "runs" / "R2"
ORIG = {"CS": R2 / "verify" / "all_CS_blind_sel.jsonl", "C": R2 / "verify" / "all_C_blind_comp.jsonl"}
WARMUP_POOL = HOME / "revision_2026" / "restricted" / "warmup_pool_ids.txt"
IDLE_MIB, IDLE_UTIL = 2000, 5          # neighbour counts as idle below these


def smi():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    return {int(a): (int(b), int(c)) for a, b, c in (l.split(", ") for l in q.strip().splitlines())}


class Watch(threading.Thread):
    def __init__(self, log, gpu, nb):
        super().__init__(daemon=True)
        self.log, self.gpu, self.nb, self.stop_ev, self.busy = log, gpu, nb, threading.Event(), None

    def run(self):
        while not self.stop_ev.is_set():
            s = smi()
            with open(self.log, "a") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "gpu": {k: s[k] for k in (self.gpu, self.nb)}}) + "\n")
            mib, util = s[self.nb]
            if mib > IDLE_MIB or util > IDLE_UTIL:
                self.busy = {"mib": mib, "util": util, "t": time.time()}
                _thread.interrupt_main()
                return
            self.stop_ev.wait(60)


ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True, choices=["CS", "C"])
ap.add_argument("--ids", required=True)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--gpu", type=int, default=7)
ap.add_argument("--neighbour", type=int, default=6)
ap.add_argument("--port", type=int, default=8140)
ap.add_argument("--tag", required=True)
ap.add_argument("--model", default="gemma-4-e4b-it")
ap.add_argument("--workers", type=int, default=32)
a = ap.parse_args()

ids = [l.strip() for l in open(a.ids) if l.strip()]
if a.limit:
    ids = ids[:a.limit]
run = HOME / "revision_2026" / "timing" / a.tag
(run / "logs").mkdir(parents=True, exist_ok=True)
(run / "verify").mkdir(exist_ok=True)
if not (run / "extract").exists():
    (run / "extract").symlink_to(R2 / "extract")          # read-only use of the reported extraction
smi_log = run / "logs" / "nvidia_smi.jsonl"
models = json.loads((HOME / "code" / "experiments_2026" / "configs" / "models.json").read_text()) \
    if (HOME / "code" / "experiments_2026" / "configs" / "models.json").exists() else {}
status = {"tag": a.tag, "system": a.system, "gpu": a.gpu, "neighbour": a.neighbour, "model": a.model,
          "workers": a.workers, "mode": "blind", "rmode": "blind", "n_notes_requested": len(ids),
          "subset_file": str(a.ids), "limit": a.limit, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

pre = smi()
with open(smi_log, "a") as f:
    f.write(json.dumps({"t": round(time.time(), 1), "phase": "precheck", "gpu": {k: pre[k] for k in (a.gpu, a.neighbour)}}) + "\n")
status["precheck"] = {str(k): {"mib": pre[k][0], "util": pre[k][1]} for k in (a.gpu, a.neighbour)}
if pre[a.neighbour][0] > IDLE_MIB or pre[a.neighbour][1] > IDLE_UTIL or pre[a.gpu][0] > IDLE_MIB:
    status.update(aborted=True, reason="GPU not idle at start")
    (run / "status.json").write_text(json.dumps(status, indent=1))
    print(json.dumps(status))
    sys.exit(3)

outs = restricted._load_outputs(run, set(ids))
assert len(outs) == len(ids), "subset note missing from R2 outputs"
items = []
for nid in ids:
    o = outs[nid]
    view = restricted._selected_view(run, nid, o)
    ex = [Assertion.from_dict(x) for x in o["assertions"]]
    items.append((nid, view, ex, [f for f in build_inventory(view) if f.eligible]))
warm = []
for nid in (l.strip() for l in open(WARMUP_POOL) if l.strip()):
    o = restricted._load_outputs(run, {nid})[nid]
    view = restricted._selected_view(run, nid, o)
    ctx = NoteContext.build(nid, view)
    warm += [(x, ctx) for x in (Assertion.from_dict(d) for d in o["assertions"])]
    if len(warm) >= 50:
        break
warm = warm[:50]

srv = restricted._server(a.model, a.gpu, a.port, run, f"verify_{a.model}")
status["server_cmd"] = srv.cmd
watch = Watch(smi_log, a.gpu, a.neighbour)
watch.start()
srv.start()
try:
    llm = LocalLLM(f"http://127.0.0.1:{a.port}/v1", a.model, timeout=600)
    llm.check()
    wu = Usage()                                            # warm-up: 50 forward reads outside the subset, discarded
    for x, ctx in warm:
        forward_read(x, ctx, llm, wu)
    t0 = time.time()
    res = run_many(a.system, items, llm, workers=a.workers, mode="blind", rmode="blind")
    wall = time.time() - t0
except KeyboardInterrupt:
    srv.stop()
    watch.stop_ev.set()
    status.update(aborted=True, reason="neighbouring GPU became busy during the run", busy=watch.busy)
    (run / "status.json").write_text(json.dumps(status, indent=1))
    print(json.dumps(status), flush=True)
    os._exit(4)
finally:
    watch.stop_ev.set()
    srv.stop()
with open(run / "verify" / f"subset_{a.system}_blind_{a.tag}.jsonl", "w") as f:
    for r in res:
        f.write(json.dumps(r) + "\n")

lat = [x for r in res for x in r["cost"]["llm_latency_s"]]
calls = sum(r["cost"]["llm_calls"] for r in res)
n_items = sum(len(r["forward"]) + len(r["reverse"]) for r in res)
# label agreement with the originally reported full-cohort run, on the same items
want = set(ids)
orig = {}
with open(ORIG[a.system]) as fh:
    for line in fh:
        r = json.loads(line)
        if r["note_id"] in want:
            orig[r["note_id"]] = r
fa = ft = ra = rt = fmiss = rmiss = 0
for r in res:
    o = orig[r["note_id"]]
    of = {x["assertion_id"]: x["label"] for x in o["forward"]}
    orv = {x["finding_id"]: x["label"] for x in o["reverse"]}
    fmiss += len(set(of) ^ {x["assertion_id"] for x in r["forward"]})
    rmiss += len(set(orv) ^ {x["finding_id"] for x in r["reverse"]})
    for x in r["forward"]:
        ft += 1
        fa += of.get(x["assertion_id"]) == x["label"]
    for x in r["reverse"]:
        rt += 1
        ra += orv.get(x["finding_id"]) == x["label"]
o_calls = sum(o["cost"]["llm_calls"] for o in orig.values())
status.update(aborted=False, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              n_notes=len(res), n_items=n_items, n_forward=ft, n_reverse=rt,
              wall_seconds=round(wall, 1), gpu_hours=round(wall / 3600, 4),
              warmup_calls=wu.calls, calls=calls, calls_per_item=calls / n_items if n_items else None,
              failed_calls=sum(r["cost"]["llm_failures"] for r in res),
              retries=sum(r["cost"]["llm_retries"] for r in res),
              prompt_tokens=sum(r["cost"]["prompt_tokens"] for r in res),
              completion_tokens=sum(r["cost"]["completion_tokens"] for r in res),
              s_per_call_mean=statistics.mean(lat) if lat else None,
              s_per_call_median=statistics.median(lat) if lat else None,
              routes=dict(Counter(x.get("route") for r in res for x in r["forward"] + r["reverse"])),
              agreement_with_reported={"forward": fa / ft if ft else None, "reverse": ra / rt if rt else None,
                                       "n_forward": ft, "n_reverse": rt,
                                       "item_set_mismatch_forward": fmiss, "item_set_mismatch_reverse": rmiss},
              reported_same_items={"calls": o_calls,
                                   "failed_calls": sum(o["cost"]["llm_failures"] for o in orig.values()),
                                   "prompt_tokens": sum(o["cost"]["prompt_tokens"] for o in orig.values()),
                                   "completion_tokens": sum(o["cost"]["completion_tokens"] for o in orig.values())},
              server={"load_seconds": srv.load_seconds},
              neighbour_max_seen=None)
mx = [json.loads(l) for l in open(smi_log)]
status["neighbour_max_seen"] = {"mib": max(x["gpu"][str(a.neighbour)][0] if isinstance(next(iter(x["gpu"])), str)
                                           else x["gpu"][a.neighbour][0] for x in mx),
                                "util": max(x["gpu"][str(a.neighbour)][1] if isinstance(next(iter(x["gpu"])), str)
                                            else x["gpu"][a.neighbour][1] for x in mx),
                                "samples": len(mx)}
(run / "status.json").write_text(json.dumps(status, indent=1))
print(json.dumps({k: v for k, v in status.items() if k != "server_cmd"}))
