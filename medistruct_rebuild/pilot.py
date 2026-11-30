"""Model-selection pilot on the synthetic DEV split (functionality and feasibility, not clinical claims).

  python -m medistruct_rebuild.pilot --models gemma-4-12b-it,ministral-3-14b --tasks compat,extract,verify \
      --data ../work/synthetic_data --gpu 6 --port 8106 --out ../work/pilot
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import experiments, metrics
from .extraction import extract_many, summarize_receipts
from .llm import LocalLLM, Usage
from .schema import Assertion
from .serving import GpuMonitor, VLLMServer, snapshot_path

ROOT = Path(__file__).resolve().parents[1]


def load_models() -> dict:
    return json.loads((ROOT / "experiments_2026" / "configs" / "models.json").read_text())["models"]


def compat(llm: LocalLLM) -> dict:
    """Structured-output compatibility probes (synthetic content)."""
    sch = {"type": "object", "additionalProperties": False, "required": ["label", "n"],
           "properties": {"label": {"type": "string", "enum": ["yes", "no"]}, "n": {"type": "integer"}}}
    ok, u = 0, Usage()
    for q in ("Is 3 greater than 2? Also give n=3.", "Is the sky green? n=0.", "Answer yes and n=7."):
        try:
            llm.chat_json([{"role": "user", "content": q + " Reply in JSON."}], sch, max_tokens=50, usage=u)
            ok += 1
        except Exception:
            pass
    return {"json_schema_valid": ok, "of": 3, "retries": u.retries}


def score_extraction(ds: dict, out_dir: Path) -> dict:
    per = {}
    tot = {m: [] for m in ("lexical", "lenient", "strict")}
    attr_all = []
    for nid, g in ds["gold"].items():
        p = out_dir / "outputs" / f"{nid}.json"
        ex = json.loads(p.read_text())["assertions"] if p.exists() else []
        elig = set(g["eligible"])
        for m in tot:
            s = metrics.semantic_scores(ex, g["assertions"], elig, m)["overall"]
            tot[m].append(s)
        per[nid] = tot["strict"][-1]
        attr_all.append((ex, g["assertions"]))
    res = {m: metrics.prf(sum(x["tp"] for x in v), sum(x["fp"] for x in v), sum(x["fn"] for x in v)) for m, v in tot.items()}
    res["strict_f1_ci"] = metrics.cluster_bootstrap(per, metrics.pooled_f1)
    ex_all = [e for ex, _ in attr_all for e in ex]
    acc = {}
    for ex, gold in attr_all:
        for k, v in metrics.attribute_accuracy(ex, gold).items():
            a = acc.setdefault(k, [0, 0])
            a[0] += (v["accuracy"] or 0) * v["n"]
            a[1] += v["n"]
    res["attribute_accuracy"] = {k: {"n": v[1], "accuracy": v[0] / v[1] if v[1] else None} for k, v in acc.items()}
    res["n_extracted"] = len(ex_all)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--tasks", default="compat,extract,verify")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n-notes", type=int, default=40)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--port", type=int, default=8106)
    ap.add_argument("--vllm", default=str(Path.home() / "medistruct_rebuild/venv_vllm/bin/vllm"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--modes", default="judge")
    ap.add_argument("--rmode", default=None)
    ap.add_argument("--systems", default="C,CS")
    a = ap.parse_args(argv)
    cfg = load_models()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = experiments.load_split(Path(a.data), a.split)
    keep = sorted(ds["notes"])[: a.n_notes]
    ds = {"notes": {n: ds["notes"][n] for n in keep}, "gold": {n: ds["gold"][n] for n in keep},
          "extractions": {n: ds["extractions"][n] for n in keep},
          "labels_forward": {k: v for k, v in ds["labels_forward"].items() if k[0] in keep},
          "labels_reverse": {k: v for k, v in ds["labels_reverse"].items() if k[0] in keep}}
    for name in a.models.split(","):
        m = cfg[name]
        rep = {"model": name, "repo": m["repo"], "revision": m["revision"], "split": a.split, "n_notes": len(keep)}
        srv = VLLMServer(a.vllm, snapshot_path(m["repo"], m["revision"]), name, a.gpu, a.port,
                         out / f"server_{name}.log", max_model_len=min(m["max_model_len"], 32768),
                         extra_args=[x for x in m["extra_args"] if "tool" not in x and "reasoning" not in x and x not in ("gemma4", "openai", "openai_gptoss")])
        try:
            with GpuMonitor(a.gpu) as mon:
                srv.start()
                rep["load_seconds"] = srv.load_seconds
                llm = LocalLLM(f"http://127.0.0.1:{a.port}/v1", name, timeout=600)
                llm.check()
                if "compat" in a.tasks:
                    rep["compat"] = compat(llm)
                if "extract" in a.tasks:
                    xd = out / f"extract_{name}"
                    t0 = time.time()
                    recs = extract_many([(n, ds["notes"][n]) for n in keep], llm, xd,
                                        {"served": name, "repo": m["repo"], "revision": m["revision"]}, workers=a.workers)
                    rep["extract_wall_s"] = round(time.time() - t0, 1)
                    s = summarize_receipts(recs)
                    s["attempt_seconds"] = metrics.latency_summary(s["attempt_seconds"])
                    rep["extract_run"] = s
                    rep["extract_scores"] = score_extraction(ds, xd)
                if "verify" in a.tasks:
                    for mode in a.modes.split(","):
                        for system in a.systems.split(","):
                            res, wall = experiments.run_system(ds, system, llm, workers=a.workers, mode=mode,
                                                               rmode=a.rmode)
                            key = f"verify_{system}" if mode == "judge" else f"verify_{system}_{mode}"
                            key += f"_r{a.rmode}" if a.rmode else ""
                            rep[key] = {"metrics": experiments.evaluate(ds, res, False),
                                        "cost": experiments.cost_summary(res, wall)}
                            with open(out / f"pred_{name}_{system}_{mode}{'_r' + a.rmode if a.rmode else ''}.jsonl", "w") as f:
                                for r in res:
                                    f.write(json.dumps({k: v for k, v in r.items() if k != "_findings"}) + "\n")
                rep["gpu_peak_mib"] = mon.peak
        except Exception as e:  # record and continue with the next model
            rep["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        finally:
            srv.stop()
        (out / f"pilot_{name}{'_' + a.modes.replace(',', '-') if a.modes != 'judge' else ''}{'_r' + a.rmode if a.rmode else ''}.json").write_text(json.dumps(rep, indent=1))
        brief = {k: rep.get(k) for k in ("model", "load_seconds", "gpu_peak_mib", "error", "compat", "extract_wall_s")}
        if "extract_scores" in rep:
            brief["extract_strict_f1"] = rep["extract_scores"]["strict"]["f1"]
            brief["extract_lexical_f1"] = rep["extract_scores"]["lexical"]["f1"]
            brief["valid"] = rep["extract_run"]["n_valid"]
        for sname in [k[len("verify_"):] for k in rep if k.startswith("verify_")]:
            if True:
                mt = rep[f"verify_{sname}"]["metrics"]
                brief[f"{sname}_flagF1"] = mt["forward"]["flag"]["f1"]
                brief[f"{sname}_omissionF1"] = mt["reverse"]["omission_incl_spurious"]["f1"]
                brief[f"{sname}_ctxF1"] = mt["reverse"]["incorrect_context"]["f1"]
                brief[f"{sname}_calls"] = rep[f"verify_{sname}"]["cost"]["llm_calls"]
        print(json.dumps(brief), flush=True)


if __name__ == "__main__":
    main()
