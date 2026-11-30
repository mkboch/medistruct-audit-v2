"""Serve one pinned model on one GPU (loopback, telemetry off), run commands against it, then stop it.

  python -m medistruct_rebuild.serve_run --model gemma-4-e4b-it --gpu 6 --port 8106 --log L -- "cmd1" "cmd2"
Commands receive LLM_URL and LLM_MODEL in their environment. Load time and peak GPU memory are written to
<log>.json. Command output goes to the caller's stdout (commands must print aggregates only).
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

VLLM = str(Path.home() / "medistruct_rebuild/venv_vllm/bin/vllm")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    sep = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--max-model-len", type=int, default=32768)
    a = ap.parse_args(argv[:sep])
    cmds = argv[sep + 1:]
    m = load_models()[a.model]
    extra = [x for x in m["extra_args"] if x not in ("--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
                                                      "openai", "--reasoning-parser", "openai_gptoss")]
    srv = VLLMServer(VLLM, snapshot_path(m["repo"], m["revision"]), a.model, a.gpu, a.port, Path(a.log + ".server.log"),
                     max_model_len=a.max_model_len, extra_args=extra)
    rec = {"model": a.model, "revision": m["revision"], "gpu": a.gpu, "commands": []}
    env = {**os.environ, "LLM_URL": f"http://127.0.0.1:{a.port}/v1", "LLM_MODEL": a.model}
    with GpuMonitor(a.gpu) as mon:
        srv.start()
        rec["load_seconds"] = srv.load_seconds
        try:
            for c in cmds:
                t0 = time.time()
                rc = subprocess.run(c, shell=True, env=env).returncode
                rec["commands"].append({"index": len(rec["commands"]), "returncode": rc, "seconds": round(time.time() - t0, 1)})
        finally:
            srv.stop()
            rec["gpu_peak_mib"] = mon.peak
            Path(a.log + ".json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "commands"} | {"returncodes": [c["returncode"] for c in rec["commands"]]}),
          flush=True)


if __name__ == "__main__":
    main()
