"""Tables (LaTeX + CSV) and vector figures generated only from machine-readable result files.

  python -m medistruct_rebuild.report --results experiments_2026 --out experiments_2026
Every number in a table or figure is read from a JSON file listed in the generated `tables/SOURCES.md`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
PAL = {"A": "#9AA5B1", "B": "#5B7083", "C": "#2F7D6D", "CS": "#58B09C", "D": "#C8913E"}
SYS_NAME = {"A": "Lexical only (A)", "B": "Lexical + rules (B)", "C": "BCSV comprehensive (C)",
            "CS": "BCSV selective (CS)", "D": "LLM, no alignment (D)"}


def _fmt(x, nd=3):
    return "--" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _ci(ci):
    return "--" if not ci or ci.get("lo") is None else f"[{ci['lo']:.3f}, {ci['hi']:.3f}]"


def write_table(rows, header, out: Path, name: str, caption: str, sources: list, note: str = ""):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")   # LF, as committed: regeneration is byte-reproducible
        w.writerow(header)
        w.writerows(rows)
    cols = "l" + "r" * (len(header) - 1)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    caption = caption.replace(r"\%", "%").replace("%", r"\%")  # escape unescaped percent signs
    lines = [r"\begin{table}[t]", r"\centering\small", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule", " & ".join(esc(h) for h in header) + r" \\",
             r"\midrule"]
    lines += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if note:
        lines.append(f"\\par\\footnotesize {esc(note)}")
    lines.append(r"\end{table}")
    _write_lf(out / f"{name}.tex", "\n".join(lines) + "\n")
    with open(out / "SOURCES.md", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"- `{name}`: " + ", ".join(f"`{s}`" for s in sources) + "\n")


def _save(fig, out: Path, name: str):
    """PDF and SVG without creation-date metadata, so regenerated figures are byte-reproducible."""
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})


def _write_lf(p: Path, text: str):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------------------------------ figures
def fig_architecture(out: Path):
    """Verification pipeline (top) and the evaluation layers of the study (bottom row)."""
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(-22, 46)
    ax.axis("off")

    def box(x, y, w, h, t, fc="#EEF3F6", ec="#5B7083", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6, weight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, c="#5B7083"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9))

    box(1, 19, 14, 9, "Clinical note\n(model-visible\nview)", bold=True)
    box(21, 31, 19, 9, "Local extractor:\nattribute-aware\nassertions")
    box(21, 6, 19, 9, "Independent\nsource-finding inventory\n(lists, sections, lexicon)")
    box(46, 31, 21, 9, "Lexical alignment:\ncandidate passages\n(exact, alias, overlap)")
    box(46, 6, 21, 9, "Finding-to-extraction\ncandidate matching")
    box(73, 31, 26, 9, "FORWARD (faithfulness)\nsmall LLM reads the passages;\ndeterministic comparison", fc="#E3F1EE", ec="#2F7D6D")
    box(73, 6, 26, 9, "REVERSE (completeness)\nsmall LLM reads the finding;\ncovered / wrong context / missing", fc="#E3F1EE", ec="#2F7D6D")
    arrow(15.5, 25, 21, 35)
    arrow(15.5, 22, 21, 11)
    arrow(40.5, 35.5, 46, 35.5)
    arrow(40.5, 10.5, 46, 10.5)
    arrow(67.5, 35.5, 73, 35.5)
    arrow(67.5, 10.5, 73, 10.5)
    arrow(32, 31, 52, 15.6, c="#9AA5B1")
    ax.text(86, 24.0, "selective routing: rules accept only\ncue-free exact matches; all else to the LLM",
            ha="center", va="center", fontsize=6.4, color="#3d4a55", style="italic")
    # evaluation layers
    ax.plot([1, 99], [1.2, 1.2], color="#C8D2DA", lw=0.8, ls="--")
    ax.text(1, -1.6, "Evaluation", ha="left", va="center", fontsize=6.8, weight="bold", color="#3d4a55")
    ev = dict(fc="#FBF4E8", ec="#C8913E")
    box(1, -19, 30, 13, "Synthetic notes (test, confirmation)\nscored against assertion-level truth:\n"
                        "flag F1, false support, omission F1", **ev)
    box(35, -19, 31, 13, "5,000 MIMIC-IV-Note summaries:\ndescriptive labels; blinded assessment of\n"
                         "200 items by two local judges\n(gpt-oss-120b, Llama 3.3 70B)", **ev)
    box(70, -19, 29, 13, "Cost: calls, tokens, latency;\ncontrolled CS vs C timing rerun\n"
                         "(1,000 notes, identical load)", **ev)
    _save(fig, out, "fig_bcsv_architecture")
    plt.close(fig)


def fig_bars(entries, metric_label, out: Path, name: str, xlim=(0, 1)):
    """entries: list of (label, value, lo, hi, color)."""
    fig, ax = plt.subplots(figsize=(5.6, 0.42 * len(entries) + 0.9))
    ys = list(range(len(entries)))[::-1]
    for y, (lab, v, lo, hi, col) in zip(ys, entries):
        ax.barh(y, v or 0, color=col, height=0.6)
        if lo is not None:
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color="#222", capsize=3, lw=0.8)
        ax.text((hi if hi is not None else v or 0) + 0.015, y, _fmt(v), va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels([e[0] for e in entries])
    ax.set_xlim(*xlim)
    ax.set_xlabel(metric_label)
    ax.grid(axis="x", color="#ddd", lw=0.5)
    ax.set_axisbelow(True)
    _save(fig, out, name)
    plt.close(fig)


def fig_error_types(rows, systems, out: Path, name: str):
    """rows: {error_type: {system: rate}}"""
    types = [t for t in rows if t not in ("none",)]
    short = {"certainty_flip": "certainty", "conflict": "conflicting\nstatements", "dose_change": "dose",
             "experiencer_flip": "experiencer", "hallucination": "hallucinated", "med_status_flip": "medication\nstatus",
             "negation_flip": "negation", "synonym": "synonym\n(accept)", "temporality_flip": "temporality"}
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    w = 0.8 / len(systems)
    for i, s in enumerate(systems):
        ax.bar([j + i * w for j in range(len(types))], [rows[t].get(s, 0) or 0 for t in types], w, color=PAL.get(s, "#777"),
               label=SYS_NAME.get(s, s))
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(types))])
    ax.set_xticklabels([short.get(t, t) for t in types], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Detection rate")
    ax.legend(fontsize=7, ncol=len(systems), loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    ax.grid(axis="y", color="#ddd", lw=0.5)
    ax.set_axisbelow(True)
    _save(fig, out, name)
    plt.close(fig)


def fig_cost(points, out: Path, name: str, xlabel: str, split: str = "test"):
    """points: list of (label, x_cost, y_f1, color)."""
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for lab, x, y, col in points:
        ax.scatter([max(x, 1)], [y], s=40, color=col, zorder=3)
        off = {"CS": (-8, -12), "C": (0, 7), "D": (6, -12)}.get(lab, (7, -3))
        ax.annotate(lab, (max(x, 1), y), textcoords="offset points", xytext=off,
                    ha="right" if lab == "CS" else "left", fontsize=8, weight="bold", color=col)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 3000)
    ax.set_xlabel(xlabel)
    split_name = {"confirm": "confirmation"}.get(split, split)
    ax.set_ylabel(f"Forward flag F1 (synthetic {split_name} split)")
    ax.set_ylim(0, 1.0)
    ax.grid(color="#ddd", lw=0.5)
    ax.set_axisbelow(True)
    _save(fig, out, name)
    plt.close(fig)
