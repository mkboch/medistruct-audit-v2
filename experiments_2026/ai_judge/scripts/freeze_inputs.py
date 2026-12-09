"""Phase 2: freeze the 200 judge inputs and record hashes (prints aggregates and hashes only).

Writes restricted/frozen_items.jsonl (item_id, category, user message exactly as the original run built it; mode 600)
and outputs/freeze_manifest.json (SHA-256 of: review zip, each sheet, review key, frozen inputs, judge prompt,
original judge scripts, recheck scripts, BCSV code files used; model revisions; item-set composition).
The user message is produced by the ORIGINAL run_judge.user_msg/load_items (imported without running the script).
"""
import csv
import hashlib
import json
import os
import zipfile
from collections import Counter
from pathlib import Path

HOME = Path.home() / "medistruct_rebuild"
J = HOME / "revision_2026" / "ai_judge"
OUT = J / "recheck_2026_12"
RST = OUT / "restricted"
sha = lambda b: hashlib.sha256(b).hexdigest()
fsha = lambda p: sha(Path(p).read_bytes())

src = (J / "scripts" / "run_judge.py").read_text()
ns = {}
exec(compile(src.split("\nap = argparse.ArgumentParser()")[0], "run_judge_head", "exec"), ns)   # defs only
items = ns["load_items"]()
key = {r["item_id"]: r for r in csv.DictReader(open(HOME / "review_key_restricted" / "review_key.csv"))}
assert [d["item_id"] for d in items] == sorted(key) and len(items) == 200
rows = [{"item_id": d["item_id"], "category": d["category"], "user_msg": ns["user_msg"](d)} for d in items]
fz = RST / "frozen_items.jsonl"
with open(fz, "w") as f:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True) + "\n")
os.chmod(fz, 0o600)
# order-independent digest: hash of sorted per-item hashes
per_item = sorted(sha(json.dumps(r, sort_keys=True).encode()) for r in rows)
with zipfile.ZipFile(HOME / "review_package" / "review_package.zip") as z:
    sheets = {n: sha(z.read(n)) for n in z.namelist()}
models = json.loads((HOME / "code" / "experiments_2026" / "configs" / "models.json").read_text())["models"]
code = HOME / "code" / "medistruct_rebuild"
man = {
    "n_items": len(rows),
    "composition": {"cs_label": dict(Counter(k["cs_label"] for k in key.values())),
                    "cs_route": dict(Counter(f"{k['cs_label']}|{k['cs_route']}" for k in key.values())),
                    "category": dict(Counter(k["category"] for k in key.values()))},
    "sha256": {
        "review_package.zip": fsha(HOME / "review_package" / "review_package.zip"),
        "review_package_members": sheets,
        "review_key.csv": fsha(HOME / "review_key_restricted" / "review_key.csv"),
        "frozen_items.jsonl": fsha(fz),
        "frozen_items_order_independent": sha("".join(per_item).encode()),
        "judge_prompt.md": fsha(J / "prompt" / "judge_prompt.md"),
        "judge_prompt.md_recorded_2026-12-08": (J / "prompt" / "judge_prompt.sha256").read_text().split()[0],
        "original_scripts": {p.name: fsha(p) for p in sorted((J / "scripts").glob("*.py"))},
        "recheck_scripts": {p.name: fsha(p) for p in sorted((OUT / "scripts").glob("*.py"))},
        "recheck_tests": {p.name: fsha(p) for p in sorted((OUT / "tests").glob("*.py"))},
        "bcsv_code": {n: fsha(code / n) for n in ("verifier.py", "rules.py", "alignment.py", "schema.py",
                                                  "inventory.py", "llm.py", "serving.py", "restricted.py")},
        "build_review.py": fsha(HOME / "review_build" / "build_review.py"),
        "INSTRUCTIONS.md": fsha(HOME / "review_build" / "INSTRUCTIONS.md"),
    },
    "model_revisions": {"gpt-oss-120b": models["gpt-oss-120b"]["revision"],
                        "llama-3.3-70b-instruct": "6f6073b423013f6a7d4d9f39144961bfbfbc386b",
                        "gemma-4-e4b-it (BCSV verifier)": models["gemma-4-e4b-it"]["revision"]},
}
assert man["sha256"]["judge_prompt.md"] == man["sha256"]["judge_prompt.md_recorded_2026-12-08"]
(OUT / "outputs").mkdir(exist_ok=True)
(OUT / "outputs" / "freeze_manifest.json").write_text(json.dumps(man, indent=1))
print(json.dumps({"n_items": man["n_items"], "composition": man["composition"],
                  "frozen_items_order_independent": man["sha256"]["frozen_items_order_independent"][:16],
                  "prompt_ok": True}))
