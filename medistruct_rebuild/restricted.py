"""Restricted-environment runner (Environment B): MIMIC-IV-Note processing on the local server.

Rules enforced here
- all per-note artifacts (views, outputs, receipts, predictions) stay under the run directory (mode 700);
- models are served on loopback by `serving.VLLMServer` with telemetry disabled;
- everything printed to stdout passes `privacy.sanitize_tree` (closed key/string allowlists, numbers only);
- exceptions are reported by class name only.

  python -m medistruct_rebuild.restricted extract  --run R --inputs <first-5000 JSONL> --model gemma-4-12b-it --gpu 6
  python -m medistruct_rebuild.restricted stats    --run R
  python -m medistruct_rebuild.restricted verify   --run R --systems A,B,CS --mode blind --model ministral-3-8b --gpu 7 [--subset gold50 --gold-csv G]
  python -m medistruct_rebuild.restricted gold50   --run R --gold-csv G [--hist-normalized DIR]
  python -m medistruct_rebuild.restricted roundtrip --run R --gold-csv G --model gemma-4-12b-it --gpu 6
  python -m medistruct_rebuild.restricted export   --run R
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from . import metrics, privacy
from .alignment import concept_match
from .extraction import SCHEMA_SHA, extract_many, extract_note, summarize_receipts
from .inventory import build_inventory
from .llm import LLMError, LocalLLM, Usage
from .pilot import load_models
from .prompts import EXTRACT_PROMPT_SHA, EXTRACT_SYSTEM, EXTRACT_USER, REGEN_PROMPT_SHA, REGEN_SYSTEM, REGEN_USER
from .schema import (ATTRIBUTES, CATEGORIES, CERTAINTY, EXPERIENCER, EXTRACTION_SCHEMA, FORWARD_LABELS, MED_STATUS,
                     POLARITY, REASON_CODES, REVERSE_LABELS, TEMPORALITY, Assertion, assertions_to_legacy,
                     coerce_assertion)
from .serving import GpuMonitor, VLLMServer, snapshot_path
from .textproc import build_view
from .verifier import PROMPT_VERSION, run_many

VLLM = str(Path.home() / "medistruct_rebuild/venv_vllm/bin/vllm")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "part_a_extraction" / "reconstructed"))

MODELS = set(load_models())
ALLOWED_STRINGS = MODELS | {"A", "B", "C", "CS", "D", "judge", "hybrid", "blind", "combo", "all", "gold50", "note", "ok",
                            "extract", "stats", "verify", "roundtrip",
                            PROMPT_VERSION, "assertion-v1", EXTRACT_PROMPT_SHA[:12], REGEN_PROMPT_SHA[:12]} | set(CATEGORIES) | set(FORWARD_LABELS) | set(REVERSE_LABELS)
ALLOWED_KEYS = {
    # structure
    "stage", "model", "verifier_model", "extractor_model", "system", "systems", "mode", "subset", "n_notes", "n_valid",
    "valid_rate", "n_resumed", "selected_attempt_counts", "1", "2", "3", "n_truncated_views_selected",
    "attempt_error_classes", "n_assertions", "n_invalid_items_dropped", "n_evidence_located", "prompt_tokens",
    "completion_tokens", "attempt_seconds", "cost", "wall_seconds", "load_seconds", "gpu_peak_mib", "notes_per_minute",
    "gpu_hours_5000_notes", "latency", "n", "mean", "median", "p90", "p99", "max", "llm_latency", "note_seconds",
    "by_category", "by_attribute", "by_label", "by_reason", "routes", "forward", "reverse", "llm_calls", "llm_failures",
    "llm_retries", "llm_calls_per_item", "share_items_llm", "n_items", "share", "count", "per_note", "rate",
    "lexical_presence_view", "lexical_presence_source", "evidence_quote_located", "evidence_quote_contains_concept",
    "assertions_per_note", "legacy_mention_items", "legacy_affirmed_items", "attribute_distribution",
    "share_supported", "share_contradicted", "share_not_established", "share_ambiguous", "missing_per_note",
    "incorrect_context_per_note", "eligible_findings_per_note", "n_eligible_findings", "symptoms", "diagnoses",
    "medications", "tp", "n_pred", "n_gold", "micro_precision", "micro_recall", "micro_f1", "new_mention",
    "new_affirmed", "new_affirmed_verified", "historical_qwen_recomputed", "jaccard_mention", "jaccard_attribute_aware",
    "roundtrip_valid", "regen_failures", "reextract_failures", "forward_supported_vs_source", "schema_valid",
    "prompt_sha256_prefix", "extract_prompt", "regen_prompt", "schema", "errors", "error_class", "verification_overhead_ratio",
    "extraction_gpu_seconds", "verification_gpu_seconds", "n_with_verification", "filter_system", "all", "regen_chars", "assertions_per_receipts", "duplicate_assertions",
    "historical_style_anchors", "items", "anchors_capped", "anchors_uncapped", "notes_at_cap", "coverage_capped",
    "coverage_uncapped", "new_affirmed_normalized", "new_mention_normalized", "historical_qwen_normalized",
    "reference_vs_displayed_predictions", "extract_shard0", "extract_shard1",
} | set(CATEGORIES) | set(FORWARD_LABELS) | set(REVERSE_LABELS) | set(REASON_CODES) | set(ATTRIBUTES) \
  | set(POLARITY) | set(TEMPORALITY) | set(CERTAINTY) | set(EXPERIENCER) | set(MED_STATUS) \
  | {"lexical", "rule", "llm", "llm_failed", "llm_batch", "llm_batch_missing", "router_accept", "malformed_json",
     "schema_invalid", "truncated", "bad_response_shape", "transport_ConnectionError", "transport_ReadTimeout",
     "http_400", "http_500", "unknown", "A", "B", "C", "CS", "D"}


def emit(obj: dict, run: Path, name: str) -> None:
    """Write the private full summary and print only the sanitised version."""
    (run / f"summary_{name}.json").write_text(json.dumps(obj, indent=1))
    clean = privacy.sanitize_tree(obj, ALLOWED_KEYS, ALLOWED_STRINGS)
    (run / f"sanitized_{name}.json").write_text(json.dumps(clean, indent=1, sort_keys=True))
    print(json.dumps(clean, sort_keys=True))


def load_inputs(path: str, limit: int = 0, only: set | None = None):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            r = json.loads(line)
            if only is None or str(r["note_id"]) in only:
                yield str(r["note_id"]), r.get("text") or ""


def gold_ids(gold_csv: str) -> set:
    csv.field_size_limit(10 ** 9)
    return {r["note_id"] for r in csv.DictReader(open(gold_csv, encoding="utf-8", errors="replace"))}


def _server(model: str, gpu: int, port: int, run: Path, tag: str, tools: bool = False) -> VLLMServer:
    m = load_models()[model]
    extra = m["extra_args"] if tools else [x for x in m["extra_args"] if x not in
                                          ("--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "openai",
                                           "--reasoning-parser", "openai_gptoss")]
    return VLLMServer(VLLM, snapshot_path(m["repo"], m["revision"]), model, gpu, port, run / "logs" / f"server_{tag}.log",
                      max_model_len=min(m["max_model_len"], 32768), extra_args=extra)


def _load_outputs(run: Path, ids=None) -> dict:
    out = {}
    for p in sorted((run / "extract" / "outputs").glob("*.json")):
        nid = p.stem
        if ids is None or nid in ids:
            out[nid] = json.loads(p.read_text())
    return out


def _selected_view(run: Path, nid: str, out: dict) -> str:
    return (run / "extract" / "views" / f"{nid}.attempt{out['selected_attempt']}.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- stages
def stage_extract(a) -> None:
    run = Path(a.run)
    m = load_models()[a.model]
    notes = list(load_inputs(a.inputs, a.limit))
    if a.nshards > 1:
        notes = [nt for i, nt in enumerate(notes) if i % a.nshards == a.shard]
    plan = tuple(tuple(int(x) for x in step.split(":")) for step in a.attempt_plan.split(","))
    srv = _server(a.model, a.gpu, a.port, run, f"extract_{a.model}_s{a.shard}")
    with GpuMonitor(a.gpu) as mon:
        srv.start()
        t0 = time.time()
        try:
            llm = LocalLLM(f"http://127.0.0.1:{a.port}/v1", a.model, timeout=900)
            llm.check()
            recs = extract_many(notes, llm, run / "extract",
                                {"served": a.model, "repo": m["repo"], "revision": m["revision"]}, workers=a.workers,
                                attempts=plan)
        finally:
            wall = time.time() - t0
            srv.stop()
    s = summarize_receipts(recs)
    s["attempt_seconds"] = metrics.latency_summary(s["attempt_seconds"])
    s["cost"] = {"wall_seconds": round(wall, 1), "load_seconds": srv.load_seconds, "gpu_peak_mib": mon.peak,
                 "notes_per_minute": len(recs) / (wall / 60) if wall else None,
                 "gpu_hours_5000_notes": (wall / 3600) * 5000 / len(recs) if recs else None}
    s.update(stage="extract", model=a.model, extract_prompt={"prompt_sha256_prefix": EXTRACT_PROMPT_SHA[:12]})
    s["attempt_error_classes"] = {k if k in ALLOWED_KEYS else "unknown": v for k, v in s["attempt_error_classes"].items()}
    emit(s, run, "extract" if a.nshards == 1 else f"extract_shard{a.shard}")


def stage_extract_summary(a) -> None:
    """Combine all receipts of a (possibly sharded / resumed) extraction run into one aggregate summary."""
    run = Path(a.run)
    recs = [json.loads(p.read_text()) for p in sorted((run / "extract" / "receipts").glob("*.json"))]
    s = summarize_receipts(recs)
    s["attempt_seconds"] = metrics.latency_summary(s["attempt_seconds"])
    s["attempt_error_classes"] = {k if k in ALLOWED_KEYS else "unknown": v for k, v in s["attempt_error_classes"].items()}
    shards = [load for load in (run / f"summary_extract_shard{i}.json" for i in range(4)) if load.exists()]
    walls = [json.loads(p.read_text())["cost"] for p in shards]
    n_sh = [json.loads(p.read_text())["n_notes"] for p in shards]
    if walls:
        gpu_s = sum(w["wall_seconds"] for w in walls)
        s["cost"] = {"wall_seconds": max(w["wall_seconds"] for w in walls), "load_seconds": walls[0]["load_seconds"],
                     "gpu_peak_mib": max(w["gpu_peak_mib"] for w in walls),
                     "notes_per_minute": sum(n_sh) / (gpu_s / 60) if gpu_s else None,
                     "gpu_hours_5000_notes": (gpu_s / 3600) * 5000 / sum(n_sh) if sum(n_sh) else None}
    s.update(stage="extract", model=a.model, extract_prompt={"prompt_sha256_prefix": EXTRACT_PROMPT_SHA[:12]})
    emit(s, run, "extract")


def stage_resanitize(a) -> None:
    """Re-run the sanitiser on private summaries that previously failed it (no recomputation)."""
    run = Path(a.run)
    for p in sorted(run.glob("summary_*.json")):
        name = p.stem[len("summary_"):]
        if (run / f"sanitized_{name}.json").exists():
            continue
        try:
            emit(json.loads(p.read_text()), run, name)
        except privacy.SanitizationError:
            print(json.dumps({"stage": "resanitize", "errors": 1, "error_class": "SanitizationError"}))


def stage_stats(a) -> None:
    run = Path(a.run)
    outs = _load_outputs(run)
    src = dict(load_inputs(a.inputs, a.limit, set(outs))) if a.inputs else {}
    cat = Counter()
    attr = {c: {k: Counter() for k in ATTRIBUTES} for c in CATEGORIES}
    lex_v, lex_s, located, contains = Counter(), Counter(), Counter(), Counter()
    per_note, leg_m, leg_a = [], Counter(), Counter()
    for nid, o in outs.items():
        view = _selected_view(run, nid, o).lower()
        source = build_view(src[nid], max_chars=10 ** 9)[0].lower() if nid in src else None
        per_note.append(len(o["assertions"]))
        for x in o["assertions"]:
            c = x["category"]
            cat[c] += 1
            for k in ATTRIBUTES:
                attr[c][k][x[k]] += 1
            con = x["concept"].lower()
            lex_v[c] += con in view
            if source is not None:
                lex_s[c] += con in source
            located[c] += x.get("evidence_start") is not None
            contains[c] += bool(x.get("evidence_quote")) and con in x["evidence_quote"].lower()
        for f in ("symptoms", "diagnoses", "medications"):
            leg_m[f] += len(o["legacy_mention"][f])
            leg_a[f] += len(o["legacy_affirmed"][f])
    # historical-style post-hoc first-occurrence anchoring of the legacy mention lists (cap 12 / 4 medications),
    # computed on the same model-visible view, for comparability with the historical lexical evidence analysis
    sys.path.insert(0, str(REPO / "part_a_extraction" / "Codes"))
    from run_extract import generate_evidence_spans
    anch_items = anch_capped = anch_uncapped = notes_at_cap = 0
    dup = 0
    for nid, o in outs.items():
        view = _selected_view(run, nid, o)
        leg = o["legacy_mention"]
        n_items = sum(len(leg[f]) for f in ("symptoms", "diagnoses", "medications"))
        capped = generate_evidence_spans(view, leg, cap_total=12, cap_meds=4)
        uncapped = generate_evidence_spans(view, leg, cap_total=10 ** 6, cap_meds=10 ** 6)
        anch_items += n_items
        anch_capped += len(capped)
        anch_uncapped += len(uncapped)
        notes_at_cap += len(capped) >= 12
        keys = [(x["category"], x["concept"].strip().lower(), x["polarity"], x["temporality"], x["experiencer"],
                 x["medication_status"]) for x in o["assertions"]]
        dup += len(keys) - len(set(keys))
    rec_total = sum(json.loads(p.read_text()).get("n_assertions", 0)
                    for p in (run / "extract" / "receipts").glob("*.json"))
    rate = lambda cnt: {c: (cnt[c] / cat[c] if cat[c] else None) for c in CATEGORIES} | {
        "all": sum(cnt.values()) / sum(cat.values()) if cat else None}
    s = {"stage": "stats", "n_valid": len(outs), "n_assertions": sum(cat.values()), "by_category": dict(cat),
         "lexical_presence_view": rate(lex_v), "evidence_quote_located": rate(located),
         "evidence_quote_contains_concept": rate(contains),
         "assertions_per_note": metrics.latency_summary(per_note),
         "assertions_per_receipts": rec_total, "duplicate_assertions": dup,
         "historical_style_anchors": {"items": anch_items, "anchors_capped": anch_capped,
                                      "anchors_uncapped": anch_uncapped, "notes_at_cap": notes_at_cap,
                                      "coverage_capped": anch_capped / anch_items if anch_items else None,
                                      "coverage_uncapped": anch_uncapped / anch_items if anch_items else None},
         "legacy_mention_items": dict(leg_m), "legacy_affirmed_items": dict(leg_a),
         "attribute_distribution": {c: {k: {v: n for v, n in cnt.items()} for k, cnt in d.items()} for c, d in attr.items()}}
    if src:
        s["lexical_presence_source"] = rate(lex_s)
    # "all" key is a string key in rate(); allow it
    emit(s, run, "stats")


def stage_verify(a) -> None:
    run = Path(a.run)
    ids = gold_ids(a.gold_csv) if a.subset == "gold50" else None
    outs = _load_outputs(run, ids)
    items = []
    for nid, o in sorted(outs.items()):
        view = _selected_view(run, nid, o)
        ex = [Assertion.from_dict(x) for x in o["assertions"]]
        fnd = [f for f in build_inventory(view) if f.eligible]
        items.append((nid, view, ex, fnd))
    systems = a.systems.split(",")
    llm_needed = any(s in ("C", "CS", "D") for s in systems)
    srv = _server(a.model, a.gpu, a.port, run, f"verify_{a.model}") if llm_needed else None
    pdir = run / "verify"
    pdir.mkdir(exist_ok=True)
    summary = {"stage": "verify", "subset": a.subset, "mode": a.mode, "verifier_model": a.model if llm_needed else None,
               "n_notes": len(items), "systems": {}}
    with GpuMonitor(a.gpu) as mon:
        llm = None
        if srv:
            srv.start()
            llm = LocalLLM(f"http://127.0.0.1:{a.port}/v1", a.model, timeout=600)
            llm.check()
        try:
            for system in systems:
                t0 = time.time()
                res = run_many(system, items, llm if system in ("C", "CS", "D") else None, workers=a.workers,
                               mode=a.mode, rmode=a.rmode)
                wall = time.time() - t0
                with open(pdir / f"{a.subset}_{system}_{a.mode}{a.tag}.jsonl", "w") as f:
                    for r in res:
                        f.write(json.dumps(r) + "\n")
                summary["systems"][system] = _verify_summary(res, items, wall)
        finally:
            if srv:
                srv.stop()
    summary["cost"] = {"load_seconds": srv.load_seconds if srv else None, "gpu_peak_mib": mon.peak if srv else None}
    emit(summary, run, f"verify_{a.subset}_{a.mode}{a.tag}")


def _verify_summary(res, items, wall) -> dict:
    acat = {(nid, a.assertion_id): a.category for nid, _, ex, _ in items for a in ex}
    fcat = {(nid, f.finding_id): f.category for nid, _, _, fnd in items for f in fnd}
    fwd = {c: Counter() for c in CATEGORIES}
    rev = {c: Counter() for c in CATEGORIES}
    reasons = Counter()
    routes = Counter()
    for r in res:
        for x in r["forward"]:
            fwd[acat[(r["note_id"], x["assertion_id"])]][x["label"]] += 1
            reasons[x.get("reason_code", "other")] += 1
            routes[x.get("route")] += 1
        for x in r["reverse"]:
            rev[fcat[(r["note_id"], x["finding_id"])]][x["label"]] += 1
            routes[x.get("route")] += 1
    tot_f = Counter()
    for c in fwd.values():
        tot_f.update(c)
    nf = sum(tot_f.values())
    n_notes = len(res)
    tot_r = Counter()
    for c in rev.values():
        tot_r.update(c)
    lat = [x for r in res for x in r["cost"]["llm_latency_s"]]
    calls = sum(r["cost"]["llm_calls"] for r in res)
    n_items = nf + sum(tot_r.values())
    return {"forward": {"by_category": {c: dict(v) for c, v in fwd.items()}, "by_label": dict(tot_f),
                        "share_supported": tot_f["supported"] / nf if nf else None,
                        "share_contradicted": tot_f["contradicted"] / nf if nf else None,
                        "share_not_established": tot_f["not_established"] / nf if nf else None,
                        "share_ambiguous": tot_f["ambiguous"] / nf if nf else None,
                        "by_reason": {k: v for k, v in reasons.items() if k in REASON_CODES}},
            "reverse": {"by_category": {c: dict(v) for c, v in rev.items()}, "by_label": dict(tot_r),
                        "n_eligible_findings": sum(tot_r.values()),
                        "missing_per_note": tot_r["missing"] / n_notes if n_notes else None,
                        "incorrect_context_per_note": tot_r["covered_incorrect_context"] / n_notes if n_notes else None,
                        "eligible_findings_per_note": sum(tot_r.values()) / n_notes if n_notes else None},
            "routes": {k: v for k, v in routes.items() if k}, "llm_calls": calls,
            "llm_calls_per_item": calls / n_items if n_items else None,
            "llm_failures": sum(r["cost"]["llm_failures"] for r in res),
            "prompt_tokens": sum(r["cost"]["prompt_tokens"] for r in res),
            "completion_tokens": sum(r["cost"]["completion_tokens"] for r in res),
            "wall_seconds": round(wall, 1), "llm_latency": metrics.latency_summary(lat),
            "note_seconds": metrics.latency_summary([r["cost"]["forward_s"] + r["cost"]["reverse_s"] + r["cost"]["prep_s"]
                                                     for r in res])}


def stage_gold50(a) -> None:
    from gold50_micro_summary import micro, split_cell
    run = Path(a.run)
    csv.field_size_limit(10 ** 9)
    rows = list(csv.DictReader(open(a.gold_csv, encoding="utf-8", errors="replace")))
    outs = _load_outputs(run, {r["note_id"] for r in rows})
    F = ("symptoms", "diagnoses", "medications")
    res = {"stage": "gold50", "n_notes": len(rows), "n_valid": len(outs)}
    gold = {r["note_id"]: {f: split_cell(r[f"gold_{f}"]) for f in F} for r in rows}

    def score(pred_by_note):
        return {f: micro([(gold[n][f], pred_by_note.get(n, {}).get(f, [])) for n in gold], f) for f in F}
    res["new_mention"] = score({n: o["legacy_mention"] for n, o in outs.items()})
    res["new_affirmed"] = score({n: o["legacy_affirmed"] for n, o in outs.items()})
    if a.filter_system:
        p = run / "verify" / f"gold50_{a.filter_system}_{a.mode}.jsonl"
        if p.exists():
            bad = {}
            for r in map(json.loads, open(p)):
                bad[r["note_id"]] = {x["assertion_id"] for x in r["forward"] if x["label"] in ("contradicted", "not_established")}
            filt = {}
            for n, o in outs.items():
                keep = [Assertion.from_dict(x) for x in o["assertions"] if x["assertion_id"] not in bad.get(n, set())]
                filt[n] = assertions_to_legacy(keep, "affirmed")
            res["new_affirmed_verified"] = score(filt)
            res["filter_system"] = a.filter_system
            res["mode"] = a.mode
    hist = {}
    if a.hist_normalized:
        for n in gold:
            p = Path(a.hist_normalized) / f"{n}.json"
            if p.exists():
                hist[n] = json.loads(p.read_text())
        res["historical_qwen_recomputed"] = score(hist)

    # normalised (concept-level) matching: abbreviation expansion, alias and medication base name, one-to-one
    cat1 = {"symptoms": "symptom", "diagnoses": "diagnosis", "medications": "medication"}

    def score_norm(pred_by_note):
        out = {}
        for f in F:
            tp = npred = ngold = 0
            for n in gold:
                G = list(dict.fromkeys(x.strip() for x in gold[n][f] if x.strip()))
                P = list(dict.fromkeys(str(x).strip() for x in pred_by_note.get(n, {}).get(f, []) if str(x).strip()))
                pairs = sorted(((concept_match(g, p_, cat1[f]), i, j) for i, g in enumerate(G) for j, p_ in enumerate(P)),
                               reverse=True)
                ug, up = set(), set()
                for s_, i, j in pairs:
                    if s_ >= 0.9 and i not in ug and j not in up:
                        ug.add(i)
                        up.add(j)
                tp, npred, ngold = tp + len(ug), npred + len(P), ngold + len(G)
            pr, rc = (tp / npred if npred else 0.0), (tp / ngold if ngold else 0.0)
            out[f] = {"tp": tp, "n_pred": npred, "n_gold": ngold, "micro_precision": pr, "micro_recall": rc,
                      "micro_f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
        return out
    res["new_affirmed_normalized"] = score_norm({n: o["legacy_affirmed"] for n, o in outs.items()})
    res["new_mention_normalized"] = score_norm({n: o["legacy_mention"] for n, o in outs.items()})
    if hist:
        res["historical_qwen_normalized"] = score_norm(hist)
    # anchoring: how much of each reference list repeats the model predictions displayed to the annotators
    disp = {r["note_id"]: {f: split_cell(r.get(f"model_{f}", "")) for f in F} for r in rows}
    res["reference_vs_displayed_predictions"] = score(disp)
    emit(res, run, "gold50" + (f"_{a.filter_system}_{a.mode}" if a.filter_system else ""))


def _strip_for_regen(o: dict) -> list[dict]:
    keep = ("category", "concept", "polarity", "temporality", "certainty", "experiencer", "medication_status", "dose",
            "route", "frequency")
    return [{k: x[k] for k in keep} for x in o["assertions"]]


def stage_roundtrip(a) -> None:
    run = Path(a.run)
    ids = gold_ids(a.gold_csv)
    outs = _load_outputs(run, ids)
    rdir = run / "roundtrip"
    for sub in ("regen", "reextract"):
        (rdir / sub).mkdir(parents=True, exist_ok=True)
    srv = _server(a.model, a.gpu, a.port, run, f"roundtrip_{a.model}")
    m = load_models()[a.model]
    u = Usage()
    regen_fail = 0
    with GpuMonitor(a.gpu) as mon:
        srv.start()
        try:
            llm = LocalLLM(f"http://127.0.0.1:{a.port}/v1", a.model, timeout=900)
            llm.check()
            texts = {}
            from concurrent.futures import ThreadPoolExecutor
            from .llm import chat_text
            regen_len = []

            def regen(nid):
                p = rdir / "regen" / f"{nid}.txt"
                if p.exists():
                    return nid, p.read_text(encoding="utf-8")
                try:
                    text, finish = chat_text(llm, [{"role": "system", "content": REGEN_SYSTEM},
                                                   {"role": "user", "content": REGEN_USER.format(
                                                       structured=json.dumps(_strip_for_regen(outs[nid]), ensure_ascii=False))}],
                                             max_tokens=6000, usage=u)
                except LLMError:
                    return nid, None
                if len(text.strip()) < 50:
                    return nid, None
                regen_len.append(len(text))
                p.write_text(text, encoding="utf-8")
                return nid, text
            with ThreadPoolExecutor(16) as ex:
                for nid, t in ex.map(regen, sorted(outs)):
                    if t is None:
                        regen_fail += 1
                    else:
                        texts[nid] = t
            recs = extract_many(sorted(texts.items()), llm, rdir / "reextract",
                                {"served": a.model, "repo": m["repo"], "revision": m["revision"], "stage": "roundtrip"},
                                workers=16)
        finally:
            srv.stop()
    jm = {f: [] for f in ("symptoms", "diagnoses", "medications")}
    ja = {f: [] for f in jm}
    key = {"symptoms": "symptom", "diagnoses": "diagnosis", "medications": "medication"}
    from .schema import MED_OFF_AT_DISCHARGE, MED_ON_AT_DISCHARGE
    coarse = lambda v: "on" if v in MED_ON_AT_DISCHARGE else "off" if v in MED_OFF_AT_DISCHARGE else v

    def jac(A, B):
        return 1.0 if not A and not B else (len(A & B) / len(A | B) if (A | B) else 1.0)
    ok = 0
    for nid in sorted(outs):
        p = rdir / "reextract" / "outputs" / f"{nid}.json"
        if not p.exists():
            continue
        ok += 1
        b = json.loads(p.read_text())
        for f, c in key.items():
            A = {x["concept"].strip().lower() for x in outs[nid]["assertions"] if x["category"] == c}
            B = {x["concept"].strip().lower() for x in b["assertions"] if x["category"] == c}
            jm[f].append(jac(A, B))
            t = lambda x: (x["concept"].strip().lower(), x["polarity"], x["temporality"], x["experiencer"],
                           coarse(x["medication_status"]))
            A2 = {t(x) for x in outs[nid]["assertions"] if x["category"] == c}
            B2 = {t(x) for x in b["assertions"] if x["category"] == c}
            ja[f].append(jac(A2, B2))
    s = {"stage": "roundtrip", "model": a.model, "n_notes": len(outs), "roundtrip_valid": ok,
         "regen_failures": regen_fail, "reextract_failures": sum(r["status"] != "ok" for r in recs),
         "regen_chars": metrics.latency_summary(regen_len),
         "jaccard_mention": {f: statistics.mean(v) if v else None for f, v in jm.items()},
         "jaccard_attribute_aware": {f: statistics.mean(v) if v else None for f, v in ja.items()},
         "regen_prompt": {"prompt_sha256_prefix": REGEN_PROMPT_SHA[:12]},
         "extract_prompt": {"prompt_sha256_prefix": EXTRACT_PROMPT_SHA[:12]},
         "cost": {"load_seconds": srv.load_seconds, "gpu_peak_mib": mon.peak},
         "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens}
    emit(s, run, "roundtrip")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "extract_summary", "resanitize", "stats", "verify", "gold50", "roundtrip"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--inputs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="gemma-4-12b-it")
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--port", type=int, default=8116)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--systems", default="A,B,CS")
    ap.add_argument("--mode", default="blind")
    ap.add_argument("--rmode", default="combo")
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--attempt-plan", default="60000:9000,60000:14000,30000:12000",
                    help="view_chars:max_tokens per attempt, comma-separated")
    ap.add_argument("--subset", default="all", choices=["all", "gold50"])
    ap.add_argument("--gold-csv")
    ap.add_argument("--filter-system", default=None)
    ap.add_argument("--hist-normalized", default=None)
    a = ap.parse_args(argv)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    os.chmod(run, 0o700)
    (run / "logs").mkdir(exist_ok=True)
    try:
        {"extract": stage_extract, "extract_summary": stage_extract_summary, "resanitize": stage_resanitize, "stats": stage_stats, "verify": stage_verify, "gold50": stage_gold50,
         "roundtrip": stage_roundtrip}[a.stage](a)
    except privacy.SanitizationError as e:
        print(json.dumps({"stage": a.stage, "errors": 1, "error_class": "SanitizationError"}))
        (run / "logs" / f"error_{a.stage}.txt").write_text(traceback.format_exc())
        sys.exit(2)
    except Exception as e:  # report class only; traceback kept privately
        (run / "logs" / f"error_{a.stage}.txt").write_text(traceback.format_exc())
        print(json.dumps({"stage": a.stage, "errors": 1, "error_class": type(e).__name__}))
        sys.exit(1)


if __name__ == "__main__":
    main()
