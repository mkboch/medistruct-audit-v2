"""Phase 3: one controlled judge pass over the FROZEN 200 inputs (prints aggregates only).

- Inputs: recheck_2026_12/restricted/frozen_items.jsonl; its order-independent SHA-256 and the prompt SHA-256 must
  equal outputs/freeze_manifest.json. The judge sees only the original system prompt and the frozen user message
  (attributes + passages); no item ID, label, route or model name.
- Item order: random.Random(seed).sample(items, 200); the seed is recorded. Requests are issued concurrently
  (--workers) in that order.
- Serving: one model at a time via medistruct_rebuild.serving.VLLMServer (127.0.0.1, HF/transformers offline,
  telemetry off), client LocalLLM (assert_local). Greedy (temperature 0, top_p 1, seed 0). gpt-oss reasoning effort
  fixed by --effort. Malformed/schema-invalid JSON (or a failed call) is retried once; then recorded as a parse
  failure (JSON) or call failure (HTTP/transport).
- Before start: GPUs 6 and 7 idle (< 2,000 MiB, < 5% util, no compute processes). After stop: waits until both
  are back below 2,000 MiB (full unload) and records it.
- --sanity: instead of the 200 items, judge the three INVENTED examples from the reviewer instructions and check the
  expected verdicts (used to validate a serving configuration, e.g. gpt-oss with tensor parallel 2).

usage: python run_judge_rr.py --model gpt-oss-120b --gpus 6,7 --pass 1 --seed 101 --effort medium
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path.home() / "medistruct_rebuild"
J = HOME / "revision_2026" / "ai_judge"
OUT = J / "recheck_2026_12"
RST = OUT / "restricted"
from medistruct_rebuild.llm import LLMError, LocalLLM, Usage  # noqa: E402
from medistruct_rebuild.serving import VLLMServer, snapshot_path  # noqa: E402

VLLM = str(HOME / "venv_vllm" / "bin" / "vllm")
MODELS = json.loads((HOME / "code" / "experiments_2026" / "configs" / "models.json").read_text())["models"]
JUDGES = {
    "gpt-oss-120b": {"repo": MODELS["gpt-oss-120b"]["repo"], "revision": MODELS["gpt-oss-120b"]["revision"],
                     "extra": ["--reasoning-parser", "openai_gptoss"], "max_model_len": 32768, "gpu_mem_util": 0.88},
    "llama-3.3-70b-instruct": {"repo": "meta-llama/Llama-3.3-70B-Instruct",
                               "revision": "6f6073b423013f6a7d4d9f39144961bfbfbc386b",
                               "extra": ["--dtype", "bfloat16"], "max_model_len": 8192, "gpu_mem_util": 0.94},
}
VERDICTS = ["Supported", "Contradicted", "Not in passages", "Unclear"]
WRONG = ["concept", "polarity", "temporality", "certainty", "experiencer", "medication status", "dose", "n/a"]
SCHEMA = {"type": "object", "required": ["verdict", "wrong_attribute", "rationale"],
          "properties": {"verdict": {"enum": VERDICTS}, "wrong_attribute": {"enum": WRONG},
                         "rationale": {"type": "string"}}}
PARSE_ERR = {"malformed_json", "schema_invalid", "truncated", "bad_response_shape"}
SANITY = [  # the three invented examples of INSTRUCTIONS.md, in the frozen user-message format
    ("Supported", "n/a", {"category": "symptom", "concept": "nausea", "polarity": "present", "temporality": "current",
                          "certainty": "", "experiencer": "patient", "medication_status": "", "dose": ""},
     "(section: history of present illness) She reports two days of nausea and vomiting."),
    ("Contradicted", "polarity", {"category": "symptom", "concept": "fever", "polarity": "present",
                                  "temporality": "current", "certainty": "", "experiencer": "patient",
                                  "medication_status": "", "dose": ""},
     "(section: review of systems) Denies fever or chills."),
    ("Not in passages", "n/a", {"category": "medication", "concept": "lisinopril", "polarity": "",
                                "temporality": "", "certainty": "", "experiencer": "",
                                "medication_status": "continued", "dose": "10 mg"},
     "(section: discharge medications) 1. Metoprolol 25 mg PO BID\n\n(section: hospital course) Blood pressure was "
     "well controlled."),
]
ATTRS = ["category", "concept", "polarity", "temporality", "certainty", "experiencer", "medication_status", "dose"]


class JudgeLLM(LocalLLM):
    def __init__(self, *a, effort=None, **k):
        super().__init__(*a, **k)
        self.effort = effort

    def _payload(self, messages, schema, max_tokens, temperature, name):
        p = super()._payload(messages, schema, max_tokens, temperature, name)
        if self.effort:
            p["reasoning_effort"] = self.effort
        return p


def smi():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,name",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    out = {}
    for l in q.strip().splitlines():
        i, m, u, n = [x.strip() for x in l.split(",", 3)]
        out[int(i)] = (int(m), int(u), n)
    return out


def apps_on(gpus):
    uu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                        text=True).stdout
    want = {l.split(", ")[1].strip() for l in uu.strip().splitlines() if int(l.split(", ")[0]) in gpus}
    ap_ = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    return [l for l in ap_.strip().splitlines() if l and l.split(", ")[0].strip() in want]


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(JUDGES))
ap.add_argument("--gpus", required=True)
ap.add_argument("--pass", dest="pass_no", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--port", type=int, default=8170)
ap.add_argument("--effort", default=None)
ap.add_argument("--max-tokens", type=int, default=8192)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--sanity", action="store_true")
a = ap.parse_args()

man = json.loads((OUT / "outputs" / "freeze_manifest.json").read_text())
prompt_p = J / "prompt" / "judge_prompt.md"
assert hashlib.sha256(prompt_p.read_bytes()).hexdigest() == man["sha256"]["judge_prompt.md"], "prompt changed"
system = prompt_p.read_text(encoding="utf-8")
items = [json.loads(l) for l in open(RST / "frozen_items.jsonl")]
digest = hashlib.sha256("".join(sorted(hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
                                       for r in items)).encode()).hexdigest()
assert digest == man["sha256"]["frozen_items_order_independent"] and len(items) == 200, "frozen inputs changed"

cfg = JUDGES[a.model]
gpus = [int(g) for g in a.gpus.split(",")]
assert set(gpus) <= {6, 7}
tp = len(gpus)
s0 = smi()
busy = {g: s0[g][:2] for g in (6, 7) if s0[g][0] > 2000 or s0[g][1] > 5}
if busy or apps_on([6, 7]):
    print(json.dumps({"aborted": True, "reason": "GPU 6 or 7 not idle", "busy": busy,
                      "n_compute_apps": len(apps_on([6, 7]))}))
    sys.exit(3)

tag = f"{a.model}{'_' + a.effort if a.effort else ''}_tp{tp}_" + ("sanity" if a.sanity else f"pass{a.pass_no}")
srv = VLLMServer(VLLM, snapshot_path(cfg["repo"], cfg["revision"]), a.model, gpus[0], a.port,
                 OUT / "logs" / f"server_{tag}.log", max_model_len=cfg["max_model_len"], gpu_mem_util=cfg["gpu_mem_util"],
                 extra_args=cfg["extra"] + (["--tensor-parallel-size", str(tp)] if tp > 1 else []))
if tp > 1:
    srv.env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    srv.env["NCCL_NVLS_ENABLE"] = "0"
vllm_ver = subprocess.run([VLLM, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1:]
meta = {"tag": tag, "model": a.model, "repo": cfg["repo"], "revision": cfg["revision"], "gpus": gpus,
        "gpu_name": s0[gpus[0]][2], "tensor_parallel": tp, "reasoning_effort": a.effort, "temperature": 0.0,
        "top_p": 1.0, "seed_sampling": 0, "max_tokens": a.max_tokens, "workers": a.workers, "json_retries": 1,
        "pass": a.pass_no, "order_seed": a.seed, "vllm": vllm_ver, "server_cmd": srv.cmd[1:],
        "env": {k: srv.env.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS",
                                            "DO_NOT_TRACK", "HF_HUB_DISABLE_TELEMETRY", "CUDA_VISIBLE_DEVICES",
                                            "NCCL_NVLS_ENABLE")},
        "prompt_sha256": man["sha256"]["judge_prompt.md"], "frozen_inputs_sha256": digest,
        "precheck": {str(g): s0[g][:2] for g in (6, 7)},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
if a.sanity:
    work = [{"item_id": f"S{i}", "user_msg": "\n".join(["Assertion:"] + [f"- {f.replace('_', ' ')}: {d[f]}" for f in ATTRS]
                                                       + ["", "Passages:", p]), "expect": (v, w)}
            for i, (v, w, d, p) in enumerate(SANITY, 1)]
else:
    work = random.Random(a.seed).sample(items, len(items))
    meta["item_order_sha256"] =hashlib.sha256("".join(r["item_id"] for r in work).encode()).hexdigest()

srv.start()
try:
    llm = JudgeLLM(f"http://127.0.0.1:{a.port}/v1", a.model, timeout=900, structured_mode="none", max_retries=1,
                   effort=a.effort)
    llm.check()

    def judge(d):
        u = Usage()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": d["user_msg"]}]
        try:
            o = llm.chat_json(msgs, SCHEMA, max_tokens=a.max_tokens, temperature=0.0, usage=u)
            res = {"item_id": d["item_id"], "verdict": o["verdict"], "wrong_attribute": o["wrong_attribute"],
                   "rationale": o["rationale"], "failure": None}
        except LLMError as e:
            res = {"item_id": d["item_id"], "verdict": None, "wrong_attribute": None, "rationale": None,
                   "failure": "parse" if str(e) in PARSE_ERR else "call", "error": str(e)}
        res.update(calls=u.calls, retries=u.retries, prompt_tokens=u.prompt_tokens,
                   completion_tokens=u.completion_tokens, latency_s=u.latency_s)
        return res

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(judge, work))
    meta["wall_seconds"] = round(time.time() - t0, 1)
finally:
    srv.stop()
    t1 = time.time()
    while time.time() - t1 < 300:
        s1 = smi()
        if all(s1[g][0] < 2000 for g in gpus):
            break
        time.sleep(5)
    meta["unloaded"] = {str(g): smi()[g][0] for g in gpus}
    meta["unload_wait_s"] = round(time.time() - t1, 1)
meta["load_seconds"] = srv.load_seconds
meta.update(n=len(res), parse_failures=sum(r["failure"] == "parse" for r in res),
            call_failures=sum(r["failure"] == "call" for r in res),
            calls=sum(r["calls"] for r in res), retries=sum(r["retries"] for r in res),
            prompt_tokens=sum(r["prompt_tokens"] for r in res),
            completion_tokens=sum(r["completion_tokens"] for r in res),
            verdicts=dict(Counter(r["verdict"] for r in res)))
if a.sanity:
    meta["sanity"] = [{"expected": w["expect"], "got": [r["verdict"], r["wrong_attribute"]]} for w, r in zip(work, res)]
    meta["sanity_pass"] = all(r["verdict"] == w["expect"][0] for w, r in zip(work, res))
else:
    p = RST / f"rr_{tag}.jsonl"
    with open(p, "w") as f:
        for r in sorted(res, key=lambda r: r["item_id"]):
            f.write(json.dumps(r) + "\n")
    os.chmod(p, 0o600)
(OUT / "outputs" / f"run_{tag}.json").write_text(json.dumps(meta, indent=1))
print(json.dumps({k: v for k, v in meta.items() if k not in ("server_cmd",)}))
sys.exit(0 if (not a.sanity or meta["sanity_pass"]) else 5)
