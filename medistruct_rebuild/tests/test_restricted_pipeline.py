"""End-to-end check of the restricted runner on SYNTHETIC notes (rule systems only, no model): every summary
must pass the allowlist sanitiser, and nothing printed may contain note text or note identifiers."""
import json

from medistruct_rebuild import restricted, synthetic
from medistruct_rebuild.schema import assertions_to_legacy
from medistruct_rebuild.textproc import build_view, sha256


def _fake_run(tmp_path, n=6):
    run = tmp_path / "run"
    for sub in ("extract/outputs", "extract/views", "extract/receipts"):
        (run / sub).mkdir(parents=True)
    inputs = tmp_path / "inputs.jsonl"
    with open(inputs, "w") as f:
        for i in range(n):
            note = synthetic.make_note(i, "test", seed=3)
            nid = f"9{i:07d}-DS-{i}"          # identifier-shaped on purpose: must never be printed
            f.write(json.dumps({"note_id": nid, "text": note.text}) + "\n")
            view, meta = build_view(note.text)
            (run / "extract/views" / f"{nid}.attempt1.txt").write_text(view)
            ex = [a for a in note.gold]
            for a in ex:
                a.evidence_quote = note.text[a.evidence_start:a.evidence_end]
            (run / "extract/outputs" / f"{nid}.json").write_text(json.dumps(
                {"note_id": nid, "selected_attempt": 1, "view_sha256": sha256(view), "assertions": [a.to_dict() for a in ex],
                 "assessment_summary": "synthetic", "legacy_mention": assertions_to_legacy(ex, "mention"),
                 "legacy_affirmed": assertions_to_legacy(ex, "affirmed")}))
    return run, inputs


def test_restricted_stats_and_verify_are_sanitised(tmp_path, capsys):
    run, inputs = _fake_run(tmp_path)
    restricted.main(["stats", "--run", str(run), "--inputs", str(inputs)])
    restricted.main(["verify", "--run", str(run), "--systems", "A,B", "--subset", "all"])
    out = capsys.readouterr().out
    lines = [json.loads(l) for l in out.strip().splitlines()]
    assert [l["stage"] for l in lines] == ["stats", "verify"]
    assert "errors" not in lines[0] and "errors" not in lines[1]
    assert "DS-" not in out and "History of Present Illness" not in out
    assert lines[1]["systems"]["B"]["forward"]["by_label"]["supported"] > 0
    assert (run / "sanitized_stats.json").exists()
