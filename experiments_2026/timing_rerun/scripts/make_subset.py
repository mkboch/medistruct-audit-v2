"""Task 3 subset: fixed random 1,000-note subset of the schema-valid R2 extractions (seed 2026).

Writes note IDs ONLY to revision_2026/restricted/ (mode 600). Prints counts and a hash only.
Also writes a disjoint warm-up note list (the remaining notes, shuffled with the same seed) so the
50-call warm-up never touches the timed items (avoids prefix-cache hits on timed prompts).
"""
import hashlib
import json
import os
import random
from pathlib import Path

from medistruct_rebuild.schema import Assertion

HOME = Path.home() / "medistruct_rebuild"
R2 = HOME / "runs" / "R2"
OUT = HOME / "revision_2026" / "restricted"
OUT.mkdir(mode=0o700, exist_ok=True)
os.chmod(OUT, 0o700)

valid, invalid = [], 0
for p in sorted((R2 / "extract" / "outputs").glob("*.json")):
    try:
        o = json.loads(p.read_text())
        [Assertion.from_dict(x) for x in o["assertions"]]
        assert (R2 / "extract" / "views" / f"{p.stem}.attempt{o['selected_attempt']}.txt").exists()
        valid.append(p.stem)
    except Exception:
        invalid += 1
orig = {json.loads(l)["note_id"] for l in open(R2 / "verify" / "all_C_blind_comp.jsonl")}
rng = random.Random(2026)
subset = rng.sample(valid, 1000)
rest = [n for n in valid if n not in set(subset)]
random.Random(2026).shuffle(rest)


def write(name, ids):
    p = OUT / name
    p.write_text("\n".join(ids) + "\n")
    os.chmod(p, 0o600)
    return hashlib.sha256(p.read_bytes()).hexdigest()


info = {"n_outputs_valid": len(valid), "n_invalid": invalid, "n_in_reported_C_run": len(orig & set(valid)),
        "subset_n": len(subset), "subset_in_reported_run": len(set(subset) & orig), "seed": 2026,
        "method": "random.Random(2026).sample(sorted(valid_ids), 1000); smoke = first 50 in sample order",
        "subset_sha256": write("subset1000_ids.txt", subset),
        "warmup_pool_sha256": write("warmup_pool_ids.txt", rest)}
(HOME / "revision_2026" / "logs" / "subset1000.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
