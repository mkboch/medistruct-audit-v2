"""Sequential vLLM server management on a dedicated GPU, with telemetry disabled and loopback-only
binding. One model at a time per GPU; the server is stopped and GPU memory checked before the next.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import requests

SAFE_ENV = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_LOGGING_LEVEL": "WARNING"}


def gpu_memory_used_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True, check=True).stdout.strip()
    return int(out.splitlines()[0])


class GpuMonitor:
    """Samples memory on one GPU every `interval` seconds; records the peak."""

    def __init__(self, gpu: int, interval: float = 0.5):
        self.gpu, self.interval, self.peak, self._stop = gpu, interval, 0, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, gpu_memory_used_mib(self.gpu))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.t.join(timeout=5)


class VLLMServer:
    def __init__(self, vllm_bin: str, model_path: str, served_name: str, gpu: int, port: int, log_path: Path,
                 max_model_len: int = 32768, gpu_mem_util: float = 0.88, extra_args: list[str] | None = None,
                 home: str | None = None):
        self.cmd = [vllm_bin, "serve", model_path, "--served-model-name", served_name, "--host", "127.0.0.1",
                    "--port", str(port), "--max-model-len", str(max_model_len),
                    "--gpu-memory-utilization", str(gpu_mem_util), "--seed", "0",
                    "--generation-config", "vllm", "--disable-log-requests"] + list(extra_args or [])
        self.gpu, self.port, self.log_path, self.served_name = gpu, port, Path(log_path), served_name
        self.env = {**os.environ, **SAFE_ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
        if home:
            self.env["HOME"] = home
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            self.env.pop(k, None)
        self.proc = None
        self.load_seconds = None

    def start(self, timeout: int = 1800, max_preexisting_mib: int = 2000) -> "VLLMServer":
        used = gpu_memory_used_mib(self.gpu)
        if used > max_preexisting_mib:
            raise RuntimeError(f"GPU {self.gpu} already has {used} MiB in use; refusing to start")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        self.proc = subprocess.Popen(self.cmd, env=self.env, stdout=open(self.log_path, "w"), stderr=subprocess.STDOUT,
                                     start_new_session=True)
        s = requests.Session()
        s.trust_env = False
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited during startup (code {self.proc.returncode}); see server log")
            try:
                r = s.get(f"http://127.0.0.1:{self.port}/v1/models", timeout=5)
                if r.ok and self.served_name in [m["id"] for m in r.json()["data"]]:
                    self.load_seconds = round(time.time() - t0, 1)
                    return self
            except requests.RequestException:
                pass
            time.sleep(3)
        self.stop()
        raise TimeoutError("vLLM did not become ready")

    def stop(self, wait_free_mib: int = 2000, timeout: int = 180) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=30)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if gpu_memory_used_mib(self.gpu) < wait_free_mib:
                return
            time.sleep(2)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def describe(self) -> dict:
        return {"served_name": self.served_name, "gpu_index": self.gpu, "load_seconds": self.load_seconds,
                "args": [a for a in self.cmd[3:] if not a.startswith("/")]}


def snapshot_path(repo_id: str, revision: str, cache: str | None = None) -> str:
    cache = cache or os.path.expanduser("~/.cache/huggingface/hub")
    p = Path(cache) / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    if not p.is_dir():
        raise FileNotFoundError(f"snapshot for {repo_id}@{revision[:10]} not in cache")
    return str(p)


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
