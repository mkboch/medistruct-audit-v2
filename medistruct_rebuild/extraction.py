"""Model-agnostic, attribute-aware extraction with per-attempt view provenance.

Every attempt stores the exact text sent to the model; evidence offsets refer to the view of the
attempt whose output was selected. Outputs are written atomically, so a run can be resumed and is
idempotent: a note with a valid output is skipped, a failed note is retried and recorded, never dropped.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .llm import LLMError, LocalLLM, Usage
from .prompts import EXTRACT_PROMPT_SHA, EXTRACT_SYSTEM, EXTRACT_USER
from .schema import EXTRACTION_SCHEMA, SCHEMA_VERSION, assertions_to_legacy, coerce_assertion
from .textproc import build_view, locate_quote, section_at, sections, sha256

SCHEMA_SHA = sha256(json.dumps(EXTRACTION_SCHEMA, sort_keys=True))

# attempt plan: (view max chars, max output tokens)
DEFAULT_ATTEMPTS = ((60000, 6000), (60000, 9000), (30000, 6000))


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def extract_note(note_id: str, text: str, llm: LocalLLM, out_dir: Path, model_meta: dict,
                 attempts=DEFAULT_ATTEMPTS, save_views: bool = True) -> dict:
    """Extract one note; returns the receipt (no clinical text)."""
    out_dir = Path(out_dir)
    res_p = out_dir / "outputs" / f"{note_id}.json"
    rec_p = out_dir / "receipts" / f"{note_id}.json"
    if res_p.exists() and rec_p.exists():
        rec = json.loads(rec_p.read_text())
        if rec.get("status") == "ok":
            rec["resumed"] = True
            return rec
    rec = {"note_id": note_id, "schema_version": SCHEMA_VERSION, "schema_sha256": SCHEMA_SHA,
           "prompt_sha256": EXTRACT_PROMPT_SHA, "model": model_meta, "attempts": [], "status": "failed"}
    for n, (max_chars, max_tokens) in enumerate(attempts, 1):
        view, vmeta = build_view(text, max_chars=max_chars)
        if save_views:
            _atomic_write(out_dir / "views" / f"{note_id}.attempt{n}.txt", view)
        u = Usage()
        t0 = time.time()
        att = {"attempt": n, "max_tokens": max_tokens, **vmeta}
        try:
            obj = llm.chat_json([{"role": "system", "content": EXTRACT_SYSTEM},
                                 {"role": "user", "content": EXTRACT_USER.format(note=view)}],
                                EXTRACTION_SCHEMA, max_tokens=max_tokens, name="clinical_assertions", usage=u)
            att.update(status="ok")
        except LLMError as e:
            obj = None
            att.update(status="error", error_class=str(e))
        att.update(seconds=round(time.time() - t0, 3), calls=u.calls, retries=u.retries,
                   prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens)
        rec["attempts"].append(att)
        if obj is None:
            continue
        secs = sections(view)
        assertions, n_bad, n_loc = [], 0, 0
        for i, raw in enumerate(obj["assertions"]):
            try:
                a = coerce_assertion(raw, f"X{i + 1}")
            except ValueError:
                n_bad += 1
                continue
            loc = locate_quote(view, a.evidence_quote)
            if loc:
                a.evidence_start, a.evidence_end = loc
                a.source_section = section_at(secs, loc[0])
                n_loc += 1
            assertions.append(a)
        result = {"note_id": note_id, "selected_attempt": n, "view_sha256": vmeta["view_sha256"],
                  "assertions": [a.to_dict() for a in assertions],
                  "assessment_summary": obj["assessment_summary"],
                  "legacy_mention": assertions_to_legacy(assertions, "mention"),
                  "legacy_affirmed": assertions_to_legacy(assertions, "affirmed")}
        _atomic_write(res_p, json.dumps(result, ensure_ascii=False))
        rec.update(status="ok", selected_attempt=n, n_assertions=len(assertions), n_invalid_items=n_bad,
                   n_evidence_located=n_loc, view_sha256=vmeta["view_sha256"], truncated=vmeta["truncated"])
        break
    _atomic_write(rec_p, json.dumps(rec))
    return rec


def extract_many(notes, llm: LocalLLM, out_dir: Path, model_meta: dict, workers: int = 32, **kw) -> list[dict]:
    """notes: iterable of (note_id, text). Concurrency is across notes only."""
    out_dir = Path(out_dir)
    for sub in ("outputs", "receipts", "views"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda nt: extract_note(nt[0], nt[1], llm, out_dir, model_meta, **kw), notes))


def summarize_receipts(receipts: list[dict]) -> dict:
    """Aggregate, text-free summary of an extraction run."""
    ok = [r for r in receipts if r["status"] == "ok"]
    atts = [a for r in receipts for a in r["attempts"]]
    err = {}
    for a in atts:
        if a["status"] != "ok":
            err[a.get("error_class", "unknown")] = err.get(a.get("error_class", "unknown"), 0) + 1
    return {"n_notes": len(receipts), "n_valid": len(ok), "valid_rate": len(ok) / len(receipts) if receipts else None,
            "n_resumed": sum(bool(r.get("resumed")) for r in receipts),
            "selected_attempt_counts": {str(k): sum(r.get("selected_attempt") == k for r in ok) for k in (1, 2, 3)},
            "n_truncated_views_selected": sum(bool(r.get("truncated")) for r in ok),
            "attempt_error_classes": err, "n_assertions": sum(r.get("n_assertions", 0) for r in ok),
            "n_invalid_items_dropped": sum(r.get("n_invalid_items", 0) for r in ok),
            "n_evidence_located": sum(r.get("n_evidence_located", 0) for r in ok),
            "prompt_tokens": sum(a.get("prompt_tokens", 0) for a in atts),
            "completion_tokens": sum(a.get("completion_tokens", 0) for a in atts),
            "attempt_seconds": [a["seconds"] for a in atts]}
