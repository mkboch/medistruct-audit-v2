"""Part B rebuild: the frozen 28-task agentic-audit comparison with a non-Qwen audit model.

The audit tools, sandbox, protocol (agent_protocol_v2), task set and scoring (v2) are unchanged. Only the model,
its sampling (model-card defaults) and, for gpt-oss, the reasoning-format setting differ. Task T29 is never run.

  python -m medistruct_rebuild.audit_agent --model gemma-4-26b-a4b-it --gpu 6 --port 8126 --stage probe
  python -m medistruct_rebuild.audit_agent --model gemma-4-26b-a4b-it --gpu 6 --port 8126 --stage run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .pilot import load_models
from .serving import GpuMonitor, VLLMServer, snapshot_path

REPO = Path(__file__).resolve().parents[1]
PB = REPO / "part_b_agentic_audit"
VLLM = str(Path.home() / "medistruct_rebuild/venv_vllm/bin/vllm")
PY_AGENT = str(Path.home() / "medistruct_rebuild/venv_agentic/bin/python")
TASKS_28 = [f"T{i:02d}" for i in range(1, 29)]

SAMPLING = {   # model-card generation defaults
    "gemma-4-26b-a4b-it": {"temperature": 1.0, "topP": 0.95, "extra_body": {"top_k": 64}},
    "gpt-oss-120b": {"temperature": 1.0, "topP": 1.0},
}
OPENCLAW_CFG = {"gemma-4-26b-a4b-it": "openclaw.audit.json5", "gpt-oss-120b": "openclaw.audit.gptoss.json5"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--port", type=int, default=8126)
    ap.add_argument("--stage", choices=["probe", "run", "all"], default="all")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--min-probe-pass", type=float, default=0.9)
    a = ap.parse_args(argv)
    m = load_models()[a.model]
    exp = a.exp or f"EXP_rebuild_{a.model.replace('-', '_')}"
    log_dir = Path.home() / "medistruct_rebuild/logs"
    srv = VLLMServer(VLLM, snapshot_path(m["repo"], m["revision"]), a.model, a.gpu, a.port,
                     log_dir / f"server_audit_{a.model}.log", max_model_len=m["max_model_len"],
                     gpu_mem_util=0.90, extra_args=m["extra_args"])
    env = {**os.environ, "AUDIT_LLM_PORT": str(a.port), "AUDIT_LLM_MODEL_ID": a.model, "AUDIT_LLM_REVISION": m["revision"],
           "AUDIT_VLLM_VERSION": "0.33.0", "AUDIT_SAMPLING_JSON": json.dumps(SAMPLING[a.model]),
           "AUDIT_OPENCLAW_CONFIG": OPENCLAW_CFG[a.model]}
    out = {"model": a.model, "revision": m["revision"], "exp": exp}
    with GpuMonitor(a.gpu) as mon:
        srv.start()
        out["load_seconds"] = srv.load_seconds
        try:
            if a.stage in ("probe", "all"):
                probe_p = PB / "runs" / "model_selection" / f"toolcalling_{a.model}.json"
                subprocess.run([PY_AGENT, "tests/test_toolcalling.py", "--port", str(a.port), "--model", a.model,
                                "--n", "5", "--out", str(probe_p)], cwd=PB, env=env, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                pr = json.loads(probe_p.read_text())
                trials = [t for p in pr["results"].values() for t in p["trials"]]
                passed, total = sum(bool(t["ok"]) for t in trials), len(trials)
                out["probe_passed"], out["probe_total"] = passed, total
                print(json.dumps(out), flush=True)
                if total and passed / total < a.min_probe_pass:
                    out["status"] = "probe_failed"
                    return out
            if a.stage in ("run", "all"):
                t0 = time.time()
                base = [PY_AGENT, "agents/run_agent.py", "--exp", exp, "--tasks", "evaluation/tasks/tasks_heldout.json"]
                tasks = sum([["--task", t] for t in TASKS_28], [])
                subprocess.run(base + ["--cond", "A", "--trials", "1"] + tasks, cwd=PB, env=env, check=True,
                               stdout=subprocess.DEVNULL)
                for k in range(1, a.trials + 1):
                    for cond in ("B", "D"):
                        subprocess.run(base + ["--cond", cond, "--trials", str(k)] + tasks, cwd=PB, env=env, check=True,
                                       stdout=subprocess.DEVNULL)
                        print(json.dumps({"exp": exp, "cond": cond, "trials_done": k,
                                          "elapsed_s": round(time.time() - t0)}), flush=True)
                out["run_seconds"] = round(time.time() - t0)
                out["status"] = "runs_complete"
        finally:
            srv.stop()
            out["gpu_peak_mib"] = mon.peak
            (log_dir / f"audit_{a.model}_{a.stage}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    main()
