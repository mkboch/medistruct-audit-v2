"""Metrics. All definitions and zero-denominator conventions are documented in METHODS.md.

Conventions
- precision = TP/(TP+FP), recall = TP/(TP+FN); either is None (undefined) when its denominator is 0;
- F1 = 2TP/(2TP+FP+FN); None when 2TP+FP+FN = 0;
- the sampling unit for confidence intervals is the note (cluster bootstrap); several findings of one
  note are never resampled independently.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from .alignment import concept_match
from .rules import material_mismatches
from .schema import MED_OFF_AT_DISCHARGE, MED_ON_AT_DISCHARGE


def prf(tp: int, fp: int, fn: int) -> dict:
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None}


# ----------------------------------------------------------------- forward (faithfulness) detection
FLAG = {"contradicted", "not_established", "ambiguous"}


def forward_detection(gold: dict, pred: dict) -> dict:
    """gold/pred: {(note_id, assertion_id): label}. Positive class = 'not supported' (needs review)."""
    keys = sorted(gold)
    c = Counter()
    by_err = defaultdict(lambda: [0, 0])
    for k in keys:
        g, p = gold[k]["label"], pred.get(k, {}).get("label", "ambiguous")
        gpos, ppos = g != "supported", p in FLAG
        c["tp"] += gpos and ppos
        c["fp"] += (not gpos) and ppos
        c["fn"] += gpos and not ppos
        c["tn"] += (not gpos) and not ppos
        c["ctp"] += g == "contradicted" and p == "contradicted"
        c["cfp"] += g != "contradicted" and p == "contradicted"
        c["cfn"] += g == "contradicted" and p != "contradicted"
        c["gold_unsupported"] += g in ("contradicted", "not_established")
        c["false_support"] += g in ("contradicted", "not_established") and p == "supported"
        c["abstain"] += p == "ambiguous"
        et = gold[k].get("error_type", "none")
        by_err[et][0] += ppos if gpos else (not ppos)   # detected (errors) / correctly accepted (no error)
        by_err[et][1] += 1
    n = len(keys)
    return {"n": n, "flag": prf(c["tp"], c["fp"], c["fn"]), "contradiction": prf(c["ctp"], c["cfp"], c["cfn"]),
            "false_support_rate": c["false_support"] / c["gold_unsupported"] if c["gold_unsupported"] else None,
            "abstention_rate": c["abstain"] / n if n else None,
            "specificity": c["tn"] / (c["tn"] + c["fp"]) if (c["tn"] + c["fp"]) else None,
            "by_error_type": {k: {"n": v[1], "rate_correct": v[0] / v[1]} for k, v in sorted(by_err.items())}}


# ----------------------------------------------------------------- reverse (completeness) detection
def reverse_detection(gold: dict, pred: dict) -> dict:
    """gold/pred keyed by (note_id, gold_finding_id); pred labels mapped onto gold findings.
    Positive class = 'missing'. A gold finding the inventory never produced is predicted 'not_flagged'."""
    c = Counter()
    for k, g in gold.items():
        p = pred.get(k, "not_flagged")
        c["tp"] += g == "missing" and p == "missing"
        c["fp"] += g != "missing" and p == "missing"
        c["fn"] += g == "missing" and p != "missing"
        c["ctx_tp"] += g == "covered_incorrect_context" and p == "covered_incorrect_context"
        c["ctx_fp"] += g != "covered_incorrect_context" and p == "covered_incorrect_context"
        c["ctx_fn"] += g == "covered_incorrect_context" and p != "covered_incorrect_context"
        c["unmapped"] += p == "not_flagged"
    return {"n": len(gold), "omission": prf(c["tp"], c["fp"], c["fn"]),
            "incorrect_context": prf(c["ctx_tp"], c["ctx_fp"], c["ctx_fn"]),
            "share_gold_not_in_inventory": c["unmapped"] / len(gold) if gold else None}


def map_inventory_to_gold(findings: list, gold_assertions: list, thr: float = 0.9) -> dict:
    """finding_id -> gold assertion_id (same category, best concept match >= thr), one-to-one greedy."""
    pairs = []
    for f in findings:
        for g in gold_assertions:
            if g["category"] == f.category:
                s = concept_match(f.concept, g["concept"], f.category)
                if s >= thr:
                    pairs.append((s, f.finding_id, g["assertion_id"]))
    pairs.sort(reverse=True)
    used_f, used_g, out = set(), set(), {}
    for s, fid, gid in pairs:
        if fid not in used_f and gid not in used_g:
            out[fid] = gid
            used_f.add(fid)
            used_g.add(gid)
    return out


# ----------------------------------------------------------------- semantic extraction scoring
def match_assertions(extracted: list[dict], gold: list[dict], thr: float = 0.9) -> list[tuple[dict, dict | None]]:
    """Greedy one-to-one matching of extracted to gold assertions by category and concept similarity.
    Ties prefer gold assertions whose attributes agree (handles one concept mentioned twice, e.g. a
    medication on two lists)."""
    pairs = []
    for i, e in enumerate(extracted):
        for j, g in enumerate(gold):
            if e["category"] != g["category"]:
                continue
            s = concept_match(e["concept"], g["concept"], e["category"])
            if s >= thr:
                agree = not material_mismatches(e, g, e["category"])
                pairs.append((s + (0.01 if agree else 0), i, j))
    pairs.sort(reverse=True)
    ui, uj, m = set(), set(), {}
    for s, i, j in pairs:
        if i not in ui and j not in uj:
            m[i] = j
            ui.add(i)
            uj.add(j)
    return [(e, gold[m[i]] if i in m else None) for i, e in enumerate(extracted)]


def _strict_ok(e: dict, g: dict) -> bool:
    """Attribute-aware correctness: no material mismatch AND gold-known polarity is stated."""
    if material_mismatches(e, g, e["category"]):
        return False
    if g.get("polarity") in ("present", "absent") and e.get("polarity") in (None, "", "unknown"):
        return False
    if e["category"] == "medication":
        gs, es = g.get("medication_status"), e.get("medication_status")
        on_off = lambda v: "on" if v in MED_ON_AT_DISCHARGE else "off" if v in MED_OFF_AT_DISCHARGE else None
        if on_off(gs) and not on_off(es):
            return False
    return True


def semantic_scores(extracted: list[dict], gold: list[dict], eligible_ids: set, mode: str = "strict") -> dict:
    """mode: lexical (concept match only) | lenient (no material mismatch, unknown allowed) |
    strict (no material mismatch, gold-known status must be stated).
    TP: correct extracted assertion matched to an eligible gold finding. FP: unmatched (unsupported) or
    incorrect extracted assertion. FN: eligible gold finding without a correct extracted assertion.
    Correct extractions of non-eligible findings (e.g. a correctly negated symptom) are neutral."""
    tp = fp = neutral = 0
    covered = set()
    by_cat = defaultdict(lambda: Counter())
    for e, g in match_assertions(extracted, gold):
        cat = e["category"]
        if g is None:
            fp += 1
            by_cat[cat]["fp"] += 1
            continue
        ok = True if mode == "lexical" else (not material_mismatches(e, g, cat)) if mode == "lenient" else _strict_ok(e, g)
        if not ok:
            fp += 1
            by_cat[cat]["fp"] += 1
        elif g["assertion_id"] in eligible_ids:
            tp += 1
            covered.add(g["assertion_id"])
            by_cat[cat]["tp"] += 1
        else:
            neutral += 1
    fn = 0
    for g in gold:
        if g["assertion_id"] in eligible_ids and g["assertion_id"] not in covered:
            fn += 1
            by_cat[g["category"]]["fn"] += 1
    return {"overall": prf(tp, fp, fn), "neutral": neutral,
            "by_category": {c: prf(v["tp"], v["fp"], v["fn"]) for c, v in sorted(by_cat.items())}}


def attribute_accuracy(extracted: list[dict], gold: list[dict]) -> dict:
    out = defaultdict(lambda: [0, 0])
    for e, g in match_assertions(extracted, gold):
        if g is None:
            continue
        for attr in ("polarity", "temporality", "certainty", "experiencer", "medication_status"):
            gv = g.get(attr)
            if gv in (None, "unknown", "not_applicable"):
                continue
            out[attr][0] += e.get(attr) == gv
            out[attr][1] += 1
        if e["category"] == "medication" and g.get("medication_status") not in (None, "unknown"):
            co = lambda v: "on" if v in MED_ON_AT_DISCHARGE else "off" if v in MED_OFF_AT_DISCHARGE else v
            out["medication_on_off"][0] += co(e.get("medication_status")) == co(g["medication_status"])
            out["medication_on_off"][1] += 1
    return {k: {"n": v[1], "accuracy": v[0] / v[1] if v[1] else None} for k, v in sorted(out.items())}


# ----------------------------------------------------------------- cluster bootstrap
def cluster_bootstrap(per_note: dict, stat_fn, n_boot: int = 2000, seed: int = 0) -> dict:
    """per_note: {note_id: anything}; stat_fn(list_of_values) -> float|None. Resamples notes."""
    ids = sorted(per_note)
    point = stat_fn([per_note[i] for i in ids])
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        v = stat_fn([per_note[ids[rng.randrange(len(ids))]] for _ in ids])
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals or point is None:
        return {"point": point, "lo": None, "hi": None, "n_units": len(ids), "unit": "note"}
    return {"point": point, "lo": vals[int(0.025 * (len(vals) - 1))], "hi": vals[int(0.975 * (len(vals) - 1))],
            "n_units": len(ids), "unit": "note", "n_boot": n_boot, "seed": seed}


def pooled_f1(counters: list) -> float | None:
    tp = sum(c["tp"] for c in counters)
    fp = sum(c["fp"] for c in counters)
    fn = sum(c["fn"] for c in counters)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None


def latency_summary(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]
    return {"n": len(s), "mean": sum(s) / len(s), "median": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": s[-1]}
