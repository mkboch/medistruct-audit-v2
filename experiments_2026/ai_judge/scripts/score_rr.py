"""Phase 4: score the controlled round-robin passes (aggregates only).

Terminology (deliberately NOT accuracy terms):
  - judge-confirmed flag proportion: among BCSV-flagged items (contradicted / not established / ambiguous), the share
    the judge did not call Supported;
  - judge disagreement rate on BCSV-supported items: among BCSV-supported items, the share the judge did not call
    Supported.
These measure agreement with an AI judge on an enriched 200-item sample; they are not clinical accuracy and do not
estimate population error rates. Pass 1 is primary; pass 2 measures repeatability. Failures are excluded from
denominators and reported.
Also: (a) independent re-verification of the ORIGINAL scores.json from the saved original judgments, (b) original vs
rerun comparison, (c) BCSV label changes on the 200 items under the corrected dose rule (from the dose re-read).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HOME = Path.home() / "medistruct_rebuild"
J = HOME / "revision_2026" / "ai_judge"
OUT = J / "recheck_2026_12"
sys.path.insert(0, str(OUT / "scripts"))
from stats_util import agreement, cohen_kappa, rate  # noqa: E402

FLAGGED = ("contradicted", "not_established", "ambiguous")
VERDICTS = ["Supported", "Contradicted", "Not in passages", "Unclear"]
CATS = ("symptom", "diagnosis", "medication")
EXACT = {"contradicted": "Contradicted", "not_established": "Not in passages", "ambiguous": "Unclear"}
JUDGE_TAGS = {"gpt-oss-120b": "gpt-oss-120b (medium)", "llama-3.3-70b-instruct": "Llama 3.3 70B Instruct"}


def confirms_flag(verdict) -> bool:
    if verdict not in VERDICTS:
        raise ValueError(verdict)
    return verdict != "Supported"


def load_key():
    return {r["item_id"]: r for r in csv.DictReader(open(HOME / "review_key_restricted" / "review_key.csv"))}


def score(jr: dict, key: dict, labels: dict) -> dict:
    ok = {i: r for i, r in jr.items() if r.get("verdict") in VERDICTS}
    flg = [i for i in ok if labels[i] in FLAGGED]
    sup = [i for i in ok if labels[i] == "supported"]
    hit = lambda i: confirms_flag(ok[i]["verdict"])
    sel = lambda ids, f: [i for i in ids if f(i)]
    s = {"n": len(jr), "n_scored": len(ok), "failures": len(jr) - len(ok),
         "verdicts": {v: sum(r["verdict"] == v for r in ok.values()) for v in VERDICTS},
         "verdicts_on_flagged": {v: sum(ok[i]["verdict"] == v for i in flg) for v in VERDICTS},
         "verdicts_on_supported": {v: sum(ok[i]["verdict"] == v for i in sup) for v in VERDICTS},
         "judge_confirmed_flags": rate(sum(map(hit, flg)), len(flg)),
         "judge_confirmed_flags_by_label": {l: rate(sum(map(hit, x)), len(x)) for l in FLAGGED
                                            for x in [sel(flg, lambda i: labels[i] == l)]},
         "judge_confirmed_flags_by_category": {c: rate(sum(map(hit, x)), len(x)) for c in CATS
                                               for x in [sel(flg, lambda i: key[i]["category"] == c)]},
         "exact_reason_concordance_on_flagged": {l: rate(sum(ok[i]["verdict"] == EXACT[l] for i in x), len(x))
                                                 for l in FLAGGED for x in [sel(flg, lambda i: labels[i] == l)]},
         "judge_disagreement_on_supported": rate(sum(map(hit, sup)), len(sup)),
         "judge_disagreement_on_supported_by_route": {rt: rate(sum(map(hit, x)), len(x)) for rt in ("routed", "bypassed")
                                                      for x in [sel(sup, lambda i: key[i]["cs_route"] == rt)]},
         "judge_disagreement_on_supported_by_category": {c: rate(sum(map(hit, x)), len(x)) for c in CATS
                                                         for x in [sel(sup, lambda i: key[i]["category"] == c)]},
         "wrong_attribute_when_contradicted": dict(Counter(r["wrong_attribute"] for r in ok.values()
                                                           if r["verdict"] == "Contradicted"))}
    return s


def pair(ja, jb, ids=None):
    ids = [i for i in (ids or sorted(ja)) if ja[i].get("verdict") in VERDICTS and jb[i].get("verdict") in VERDICTS]
    va, vb = [ja[i]["verdict"] for i in ids], [jb[i]["verdict"] for i in ids]
    ba, bb = [v == "Supported" for v in va], [v == "Supported" for v in vb]
    return {"n": len(ids), "kappa_4class": cohen_kappa(va, vb, VERDICTS), "agreement_4class": agreement(va, vb),
            "kappa_binary": cohen_kappa(ba, bb, [True, False]), "agreement_binary": agreement(ba, bb),
            "n_verdict_changed": sum(x != y for x, y in zip(va, vb))}


def both_disagree(ja, jb, labels):
    n = 0
    for i in ja:
        if ja[i].get("verdict") in VERDICTS and jb[i].get("verdict") in VERDICTS:
            sa, sb, ver = ja[i]["verdict"] == "Supported", jb[i]["verdict"] == "Supported", labels[i] == "supported"
            n += (sa == sb) and (sa != ver)
    return n


def main():
    key = load_key()
    rows = {r["item_id"]: r for r in map(json.loads, open(OUT / "restricted" / "audit_items.jsonl"))}
    lab0 = {i: key[i]["cs_label"] for i in key}
    res = {}
    # (a) re-verify the ORIGINAL scores from saved judgments ---------------------------------------------------
    orig_j = {t: {r["item_id"]: r for r in map(json.loads, open(J / "restricted" / f"judgments_{t}.jsonl"))}
              for t in ("gpt-oss-120b_medium", "llama-3.3-70b-instruct")}
    orig_scores = json.loads((J / "outputs" / "scores.json").read_text())
    ver = {}
    for t, jr in orig_j.items():
        s = score(jr, key, lab0)
        o = orig_scores["judges"][t]
        # original used z = 1.959964 (rounded); recheck uses the exact 0.975 quantile -> bounds differ at ~1e-7
        same = lambda x, y: x["k"] == y["k"] and x["n"] == y["n"] and (x["n"] == 0 or (
            abs(x["lo"] - y["lo"]) < 1e-6 and abs(x["hi"] - y["hi"]) < 1e-6))
        ver[t] = {"flag_rate_identical": same(s["judge_confirmed_flags"], o["flag_precision"]),
                  "supported_rate_identical": same(s["judge_disagreement_on_supported"], o["false_support"]),
                  "by_label_identical": all(same(s["judge_confirmed_flags_by_label"][l], o["flag_precision_by_label"][l])
                                            for l in FLAGGED),
                  "by_category_identical": all(same(s["judge_confirmed_flags_by_category"][c],
                                                    o["flag_precision_by_category"][c]) for c in CATS),
                  "by_route_identical": all(same(s["judge_disagreement_on_supported_by_route"][r],
                                                 o["false_support_by_route"][r]) for r in ("routed", "bypassed"))}
    p0 = pair(orig_j["gpt-oss-120b_medium"], orig_j["llama-3.3-70b-instruct"])
    ob = orig_scores["between_judges"]
    ver["kappa_identical"] = abs(p0["kappa_4class"] - ob["kappa_4class"]) < 1e-12 and \
        abs(p0["kappa_binary"] - ob["kappa_binary"]) < 1e-12
    ver["both_disagree_identical"] = both_disagree(orig_j["gpt-oss-120b_medium"], orig_j["llama-3.3-70b-instruct"],
                                                   lab0) == ob["both_disagree_with_verifier"]
    res["original_scoring_reverified"] = ver
    # (c) corrected BCSV labels on the 200 items ---------------------------------------------------------------
    lab1 = dict(lab0)
    dr = OUT / "restricted" / "dose_reread.jsonl"
    changes = Counter()
    if dr.exists():
        fixed = {}
        for r in map(json.loads, open(dr)):
            if r["run"] == "R2_CS" and r.get("label_fixed_rule"):
                fixed[(r["ctx"][1], r["assertion_id"])] = r
        for i, k in key.items():
            f = fixed.get((k["note_id"], k["assertion_id"]))
            if f and f["label_fixed_rule"] != f["label_original_rule"]:
                lab1[i] = f["label_fixed_rule"]
                changes[f"{lab0[i]}->{lab1[i]}"] += 1
    res["bcsv_label_changes_on_review_items"] = dict(changes)
    res["composition_original"] = {"flagged": sum(l in FLAGGED for l in lab0.values()),
                                   "supported": sum(l == "supported" for l in lab0.values())}
    res["composition_corrected"] = {"flagged": sum(l in FLAGGED for l in lab1.values()),
                                    "supported": sum(l == "supported" for l in lab1.values())}
    res["verifier_call_failures_among_flagged"] = sum(r["cs_route_raw"] == "llm_failed" for r in rows.values())
    # (d) round-robin passes ----------------------------------------------------------------------------------
    rr = {}
    for p in sorted((OUT / "restricted").glob("rr_*_pass*.jsonl")):
        tag = p.stem.removeprefix("rr_")
        model = next(m for m in JUDGE_TAGS if tag.startswith(m))
        rr[(model, int(tag.rsplit("pass", 1)[1]))] = {r["item_id"]: r for r in map(json.loads, open(p))}
    res["passes"] = {}
    for (m, pn), jr in sorted(rr.items()):
        s = score(jr, key, lab0)
        nf = [i for i in jr if rows[i]["cs_route_raw"] != "llm_failed"]
        s["judge_confirmed_flags_excl_verifier_call_failures"] = score({i: jr[i] for i in nf}, key, lab0)["judge_confirmed_flags"]
        if changes:
            s["corrected_labels"] = {k: v for k, v in score(jr, key, lab1).items()
                                     if k in ("judge_confirmed_flags", "judge_disagreement_on_supported",
                                              "judge_disagreement_on_supported_by_route")}
        meta = json.loads(next((OUT / "outputs").glob(f"run_{m}*_pass{pn}.json")).read_text())
        s["run"] = {k: meta.get(k) for k in ("tag", "gpus", "gpu_name", "tensor_parallel", "order_seed",
                                             "item_order_sha256", "wall_seconds", "load_seconds", "calls", "retries",
                                             "parse_failures", "call_failures", "prompt_tokens", "completion_tokens",
                                             "unloaded", "started_utc")}
        res["passes"][f"{m}|pass{pn}"] = s
    G, L = "gpt-oss-120b", "llama-3.3-70b-instruct"
    if (G, 1) in rr and (L, 1) in rr:
        res["between_judges_pass1"] = pair(rr[(G, 1)], rr[(L, 1)])
        res["between_judges_pass1"]["both_disagree_with_bcsv"] = both_disagree(rr[(G, 1)], rr[(L, 1)], lab0)
    if (G, 2) in rr and (L, 2) in rr:
        res["between_judges_pass2"] = pair(rr[(G, 2)], rr[(L, 2)])
        res["between_judges_pass2"]["both_disagree_with_bcsv"] = both_disagree(rr[(G, 2)], rr[(L, 2)], lab0)
    for m, ot in ((G, "gpt-oss-120b_medium"), (L, "llama-3.3-70b-instruct")):
        if (m, 1) in rr and (m, 2) in rr:
            res[f"within_{m}_pass1_vs_pass2"] = pair(rr[(m, 1)], rr[(m, 2)])
        if (m, 1) in rr:
            res[f"original_vs_pass1_{m}"] = pair(orig_j[ot], rr[(m, 1)])
    res["original_between_judges"] = p0 | {"both_disagree_with_bcsv": ob["both_disagree_with_verifier"]}
    (OUT / "outputs" / "scores_rr.json").write_text(json.dumps(res, indent=1))
    table(res)
    print(json.dumps(res, indent=1))


def table(res):
    fmt = lambda r: "--" if r["p"] is None else f"{r['p']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Model-based assessment of the 200 enriched review items (150 flagged and 50 supported by "
             r"selective BCSV) by two local LLM judges that saw only the assertion attributes and the passages shown "
             r"to clinicians. Judge-confirmed flags: share of BCSV-flagged items the judge did not call Supported. "
             r"Judge disagreement on supported: share of BCSV-supported items the judge did not call Supported (routed "
             r"to the verifier model / accepted by the router). Primary pass 1; repeatability: Cohen's $\kappa$ "
             r"between pass 1 and pass 2 of the same judge (four verdicts). Wilson 95\% CIs. Agreement with an AI "
             r"judge on an enriched sample, not clinical accuracy or population error rates.}",
             r"\label{tab:ai_judge_revised}", r"\begin{tabular}{@{}lllllc@{}}", r"\toprule",
             r"Judge & Judge-confirmed flags & Disagreement on supported & Routed & Bypassed & Pass 1 vs 2 $\kappa$ \\",
             r" & (n = 150) & (n = 50) & (n = 30) & (n = 20) & \\", r"\midrule"]
    csvrows = [["judge", "judge_confirmed_flags", "disagreement_supported", "routed", "bypassed", "kappa_pass1_vs_2"]]
    for m in ("gpt-oss-120b", "llama-3.3-70b-instruct"):
        s = res["passes"].get(f"{m}|pass1")
        if not s:
            continue
        w = res.get(f"within_{m}_pass1_vs_pass2", {}).get("kappa_4class")
        rt = s["judge_disagreement_on_supported_by_route"]
        cells = [JUDGE_TAGS[m], fmt(s["judge_confirmed_flags"]), fmt(s["judge_disagreement_on_supported"]),
                 f"{rt['routed']['k']}/{rt['routed']['n']}", f"{rt['bypassed']['k']}/{rt['bypassed']['n']}",
                 "--" if w is None else f"{w:.3f}"]
        lines.append(" & ".join(cells) + r" \\")
        csvrows.append(cells)
    bj = res.get("between_judges_pass1")
    lines += [r"\midrule"]
    if bj:
        lines.append(r"\multicolumn{6}{@{}l}{Between judges (pass 1): $\kappa$ = " + f"{bj['kappa_4class']:.3f}"
                     + r" (four verdicts), " + f"{bj['kappa_binary']:.3f}" + r" (Supported vs not); both judges "
                     + f"disagree with BCSV on {bj['both_disagree_with_bcsv']} items." + r"} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "tables" / "ai_judge_revised.tex").write_text("\n".join(lines) + "\n")
    with open(OUT / "tables" / "ai_judge_revised.csv", "w", newline="") as f:
        csv.writer(f).writerows(csvrows)


if __name__ == "__main__":
    main()
