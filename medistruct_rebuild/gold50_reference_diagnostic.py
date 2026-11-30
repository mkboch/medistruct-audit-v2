"""How far the Gold50 reference lists repeat the predictions displayed to annotators.

Runs on the private server with PYTHONPATH=part_a_extraction/reconstructed; prints aggregate counts only
(no text, no note IDs). Usage: python gold50_reference_diagnostic.py <gold50_annotation.csv>
"""
import csv, sys, json, re
from gold50_micro_summary import split_cell
csv.field_size_limit(10 ** 9)
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8", errors="replace")))
out = {}
for f in ("symptoms", "diagnoses", "medications"):
    n_same_list = n_same_set = g_items = g_exact = g_sub = d_items = g_paren = g_colon = cell_eq = 0
    for r in rows:
        G = [x.strip().lower() for x in split_cell(r[f"gold_{f}"]) if x.strip()]
        D = [x.strip().lower() for x in split_cell(r.get(f"model_{f}", "")) if x.strip()]
        cell_eq += r[f"gold_{f}"].strip() == r.get(f"model_{f}", "").strip()
        n_same_list += G == D
        n_same_set += set(G) == set(D)
        g_items += len(G); d_items += len(D)
        g_exact += sum(g in D for g in G)
        g_sub += sum(any(d in g or g in d for d in D) for g in G)
        g_paren += sum("(" in g for g in G); g_colon += sum(":" in g for g in G)
    out[f] = dict(notes=len(rows), raw_cell_identical=cell_eq, same_list=n_same_list, same_set=n_same_set,
                  gold_items=g_items, displayed_items=d_items, gold_items_exact_in_displayed=g_exact,
                  gold_items_substring_overlap=g_sub, gold_items_with_paren=g_paren, gold_items_with_colon=g_colon)
print(json.dumps(out))
