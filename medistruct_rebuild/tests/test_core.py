"""CPU-only tests on synthetic text. No restricted data, no GPU."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from medistruct_rebuild import alignment, inventory, lexicon, metrics, privacy, rules, schema, synthetic, textproc
from medistruct_rebuild.llm import EndpointNotLocal, LLMError, LocalLLM, assert_local
from medistruct_rebuild.verifier import NoteContext, verify_forward, verify_reverse

# ------------------------------------------------------------------ 1 schema / representation
def test_assertion_enums_and_coercion():
    a = schema.coerce_assertion({"category": "symptoms", "concept": "chest pain", "polarity": "denied??"}, "X1")
    assert a.category == "symptom" and a.polarity == "unknown"          # OOV -> unknown, never guessed
    m = schema.coerce_assertion({"category": "medication", "concept": "aspirin", "certainty": "confirmed"}, "X2")
    assert m.certainty == "not_applicable" and m.medication_status == "unknown"
    with pytest.raises(ValueError):
        schema.coerce_assertion({"category": "lab", "concept": "x"}, "X3")
    with pytest.raises(ValueError):
        schema.Assertion("Z", "symptom", "cough", medication_status="started")


def test_legacy_conversion_preserves_uncertainty():
    legacy = {"symptoms": ["chest pain"], "diagnoses": ["pneumonia"], "medications": ["aspirin 81 mg"]}
    a = schema.legacy_to_assertions(legacy)
    assert all(x.polarity == "unknown" and x.temporality == "unknown" for x in a)
    assert [x.medication_status for x in a if x.category == "medication"] == ["unknown"]
    back = schema.assertions_to_legacy(a, "mention")
    assert back == {"symptoms": ["chest pain"], "diagnoses": ["pneumonia"], "medications": ["aspirin 81 mg"]}


def test_affirmed_projection():
    a = [schema.Assertion("1", "symptom", "cough", polarity="absent"),
         schema.Assertion("2", "diagnosis", "copd", certainty="ruled_out", polarity="absent"),
         schema.Assertion("3", "medication", "warfarin", certainty="not_applicable", medication_status="stopped"),
         schema.Assertion("4", "symptom", "fever", polarity="present", temporality="current")]
    assert schema.assertions_to_legacy(a, "affirmed") == {"symptoms": ["fever"], "diagnoses": [], "medications": []}


# ------------------------------------------------------------------ 2 text views and offsets
def test_view_provenance_and_quote_location():
    note = "Chief Complaint:\nchest   pain\r\n\nHistory of Present Illness:\nShe denies fever.\n"
    view, meta = textproc.build_view(note, max_chars=1000)
    assert meta["view_sha256"] == textproc.sha256(view) and not meta["truncated"]
    s, e = textproc.locate_quote(view, "She  denies fever")
    assert view[s:e].lower().startswith("she denies")
    long_view, m2 = textproc.build_view("x" * 5000, max_chars=1000)
    assert m2["truncated"] and "[...TRUNCATED...]" in long_view and m2["model_text_chars"] == len(long_view)


def test_sections_and_sentences_offsets():
    v = "Chief Complaint:\ncough\n\nFamily History:\nMother with asthma.\n\nDischarge Medications:\n1. Aspirin 81 mg PO daily\n"
    for s in textproc.sentences(v):
        assert v[s.start:s.end] == s.text
    secs = {s.section for s in textproc.sentences(v)}
    assert {"chief_complaint", "family_history", "discharge_medications"} <= secs


# ------------------------------------------------------------------ 3 context rules
@pytest.mark.parametrize("sent,concept,cat,expect", [
    ("She denies chest pain or fever.", "fever", "symptom", {"polarity": "absent"}),
    ("Reports chest pain, but no fever.", "chest pain", "symptom", {"polarity": "present"}),
    ("Reports chest pain, but no fever.", "fever", "symptom", {"polarity": "absent"}),
    ("Pneumonia was ruled out.", "Pneumonia", "diagnosis", {"polarity": "absent", "certainty": "ruled_out"}),
    ("Concern for pulmonary embolism.", "pulmonary embolism", "diagnosis", {"certainty": "suspected"}),
    ("History of myocardial infarction.", "myocardial infarction", "diagnosis", {"temporality": "historical"}),
    ("Mother with breast cancer.", "breast cancer", "diagnosis", {"experiencer": "family"}),
    ("Cellulitis, resolved.", "Cellulitis", "diagnosis", {"temporality": "resolved", "polarity": "present"}),
    ("Return if you develop fever.", "fever", "symptom", {"temporality": "future"}),
])
def test_infer_context(sent, concept, cat, expect):
    i = sent.lower().find(concept.lower())
    got = rules.infer_context(sent, i, i + len(concept), "brief_hospital_course", cat)["attrs"]
    for k, v in expect.items():
        assert got[k] == v, (k, got)


def test_medication_status_cues_and_mismatch():
    assert rules.med_status_from_sentence("Warfarin was held due to bleeding.", "x") == "held"
    assert rules.med_status_from_sentence("Metoprolol was discontinued.", "x") == "stopped"
    assert rules.med_status_from_sentence("Started apixaban.", "x") == "started"
    assert rules.med_status_from_sentence("1. Aspirin 81 mg", "discharge_medications") == "discharge"
    mm = rules.material_mismatches({"medication_status": "continued", "dose": "40 mg"},
                                   {"medication_status": "stopped", "dose": "20 mg"}, "medication")
    assert mm == ["medication_status", "dose"]
    assert rules.material_mismatches({"polarity": "unknown"}, {"polarity": "absent"}, "symptom") == []


# ------------------------------------------------------------------ 4 alignment / retrieval
def test_retrieval_abbrev_and_duplicates():
    v = "History of Present Illness:\nShe has SOB and SOB on exertion.\n\nPast Medical History:\n- HTN\n"
    sents = textproc.sentences(v)
    c = alignment.retrieve("shortness of breath", "symptom", sents)
    assert c and c[0].match_type == "alias"
    assert alignment.concept_match("atrial fibrillation", "afib", "diagnosis") >= 0.95
    assert alignment.concept_match("metoprolol tartrate 25 mg", "Metoprolol", "medication") >= 0.9
    assert lexicon.med_base("1. Insulin glargine 10 units SC at bedtime") == "insulin glargine"


# ------------------------------------------------------------------ 5 synthetic generator + labels
def test_synthetic_gold_offsets_and_determinism():
    n1 = synthetic.make_note(3, "test", seed=1)
    n2 = synthetic.make_note(3, "test", seed=1)
    assert n1.text == n2.text
    syn = dict(synthetic.SYMPTOMS + synthetic.DIAGNOSES)
    for g in n1.gold:
        span = n1.text[g.evidence_start:g.evidence_end].lower()
        assert g.concept.lower() in span or any(x.lower() == span for x in syn.get(g.concept, []))


def test_vocab_split_disjoint():
    dev = {c for c, _ in synthetic.split_vocab(synthetic.SYMPTOMS, "dev")}
    test = {c for c, _ in synthetic.split_vocab(synthetic.SYMPTOMS, "test")}
    assert dev and test and not dev & test


def test_challenge_labels_consistent(tmp_path):
    stats = synthetic.build_dataset(tmp_path, n_dev=4, n_test=8, seed=0)
    assert stats["test"]["notes"] == 8
    ex = [json.loads(l) for l in open(tmp_path / "test_extractions.jsonl")]
    lab = [json.loads(l) for l in open(tmp_path / "test_labels_forward.jsonl")]
    ids = {(r["note_id"], a["assertion_id"]) for r in ex for a in r["assertions"]}
    assert ids == {(r["note_id"], r["assertion_id"]) for r in lab}
    gold = {r["note_id"]: r for r in map(json.loads, open(tmp_path / "test_gold.jsonl"))}
    for r in map(json.loads, open(tmp_path / "test_labels_reverse.jsonl")):
        assert r["finding_id"] in gold[r["note_id"]]["eligible"]
    # gold file must not be needed to read extractions (separate files)
    assert "label" not in open(tmp_path / "test_extractions.jsonl").read()


def test_error_injection_changes_structure_not_note():
    note = synthetic.make_note(5, "test", seed=0)
    ex, fwd, _ = synthetic.make_challenge(note, seed=0, p_perturb=1.0, p_omit=0.0)
    gold = {g.assertion_id: g for g in note.gold}
    for e, f in zip(sorted(ex, key=lambda a: a.assertion_id), sorted(fwd, key=lambda r: r["assertion_id"])):
        pass
    for r in fwd:
        if r["label"] == "contradicted":
            e = next(a for a in ex if a.assertion_id == r["assertion_id"])
            g = gold[r["gold_id"]]
            assert rules.material_mismatches(e.to_dict(), g.to_dict(), e.category), r["error_type"]


# ------------------------------------------------------------------ 6 inventory and verification (rule systems)
def test_inventory_finds_med_status_and_diagnoses():
    note = synthetic.make_note(7, "test", seed=0)
    inv = inventory.build_inventory(note.text)
    gold_elig = [g for g in note.gold if synthetic.eligible(g) and g.category == "medication"]
    found = {f.concept: f.attrs["medication_status"] for f in inv if f.category == "medication"}
    for g in gold_elig:
        assert lexicon.med_base(g.concept) in found
        assert found[lexicon.med_base(g.concept)] == g.medication_status


def test_lexical_baseline_misses_negation_but_rules_catch_it():
    v = "History of Present Illness:\nShe denies chest pain.\n"
    ctx = NoteContext.build("n", v)
    a = [schema.Assertion("E1", "symptom", "chest pain", polarity="present", temporality="current", experiencer="patient")]
    assert verify_forward("A", a, ctx)[0]["label"] == "supported"
    assert verify_forward("B", a, ctx)[0]["label"] == "contradicted"


def test_reverse_rule_flags_missing_and_context():
    v = ("Discharge Medications:\n1. Aspirin 81 mg PO daily\n2. Apixaban 5 mg PO BID\n\n"
         "Medications on Admission:\n1. Aspirin 81 mg PO daily\n")
    ctx = NoteContext.build("n", v)
    inv = [f for f in inventory.build_inventory(v) if f.eligible]
    ex = [schema.Assertion("E1", "medication", "aspirin", certainty="not_applicable", medication_status="stopped")]
    out = {r["finding_id"]: r["label"] for r in verify_reverse("B", inv, ex, ctx)}
    labels = sorted(out.values())
    assert labels == ["covered_incorrect_context", "missing"]


# ------------------------------------------------------------------ 7 metrics
def test_metric_zero_denominators():
    assert metrics.prf(0, 0, 0) == {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "f1": None}
    r = metrics.prf(0, 0, 3)
    assert r["precision"] is None and r["recall"] == 0 and r["f1"] == 0


def test_semantic_scores_modes():
    gold = [{"assertion_id": "G1", "category": "symptom", "concept": "fever", "polarity": "absent", "temporality": "current",
             "experiencer": "patient", "certainty": "unknown", "medication_status": "not_applicable"},
            {"assertion_id": "G2", "category": "symptom", "concept": "cough", "polarity": "present", "temporality": "current",
             "experiencer": "patient", "certainty": "unknown", "medication_status": "not_applicable"}]
    ext = [{**gold[0], "assertion_id": "E1", "polarity": "present"},        # negation error
           {**gold[1], "assertion_id": "E2", "polarity": "unknown"}]         # status not stated
    lex = metrics.semantic_scores(ext, gold, {"G2"}, "lexical")["overall"]
    strict = metrics.semantic_scores(ext, gold, {"G2"}, "strict")["overall"]
    assert lex["tp"] == 1 and lex["fp"] == 0
    assert strict["tp"] == 0 and strict["fp"] == 2 and strict["fn"] == 1


def test_forward_detection_and_bootstrap():
    gold = {("n1", "a"): {"label": "supported"}, ("n1", "b"): {"label": "contradicted", "error_type": "negation_flip"},
            ("n2", "c"): {"label": "not_established", "error_type": "hallucination"}}
    pred = {("n1", "a"): {"label": "supported"}, ("n1", "b"): {"label": "supported"}, ("n2", "c"): {"label": "not_established"}}
    m = metrics.forward_detection(gold, pred)
    assert m["flag"]["tp"] == 1 and m["flag"]["fn"] == 1 and m["false_support_rate"] == 0.5
    ci = metrics.cluster_bootstrap({"n1": 1.0, "n2": 0.0}, lambda xs: sum(xs) / len(xs), n_boot=200)
    assert ci["unit"] == "note" and 0 <= ci["lo"] <= ci["hi"] <= 1


def test_latency_and_cost_summary():
    s = metrics.latency_summary([0.1, 0.2, 0.3, 10.0])
    assert s["median"] in (0.2, 0.3) and s["max"] == 10.0 and s["n"] == 4


# ------------------------------------------------------------------ 8 privacy sanitiser
def test_sanitizer_allows_only_declared_values():
    spec = {"n_notes": "int", "f1": "num", "system": privacy.SYSTEM_ENUM,
            "by_category": ("map", privacy.CAT_ENUM, privacy.PRF)}
    ok = privacy.sanitize({"n_notes": 5, "f1": 0.5, "system": "C",
                           "by_category": {"symptom": {"tp": 1, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.5, "f1": 0.667}}}, spec)
    assert ok["system"] == "C"
    for bad in ({"n_notes": "5"}, {"system": "patient denies chest pain"}, {"note_id": 1},
                {"by_category": {"00000000-DS-0": {}}}, {"f1": float("nan")}, {"n_notes": True}):
        with pytest.raises(privacy.SanitizationError) as e:
            privacy.sanitize(bad, spec)
        assert "chest" not in str(e.value) and "00000000" not in str(e.value)


# ------------------------------------------------------------------ 9 local-only LLM client (fake server)
class _Fake(BaseHTTPRequestHandler):
    replies = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({"data": [{"id": "fake-model"}]})

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        json.loads(self.rfile.read(n))
        body = _Fake.replies.pop(0) if _Fake.replies else "{}"
        self._send({"choices": [{"message": {"content": body}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@pytest.fixture()
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_endpoint_must_be_local():
    for url in ("http://10.0.0.5:8000/v1", "https://127.0.0.1:8000/v1", "http://example.org/v1"):
        with pytest.raises(EndpointNotLocal):
            assert_local(url)
    assert_local("http://127.0.0.1:8000/v1")


def test_llm_retries_and_invalid_responses(fake_server):
    llm = LocalLLM(fake_server, "fake-model", max_retries=2)
    llm.check()
    sch = {"type": "object", "required": ["x"], "properties": {"x": {"type": "integer"}}}
    _Fake.replies = ["not json", '{"x": "str"}', '{"x": 3}']
    assert llm.chat_json([{"role": "user", "content": "q"}], sch) == {"x": 3}
    _Fake.replies = ["bad", "bad", "bad"]
    with pytest.raises(LLMError) as e:
        llm.chat_json([{"role": "user", "content": "q"}], sch)
    assert str(e.value) == "malformed_json"


def test_extraction_resume_and_failure_recording(fake_server, tmp_path):
    from medistruct_rebuild.extraction import extract_many, summarize_receipts
    llm = LocalLLM(fake_server, "fake-model", max_retries=0)
    good = json.dumps({"assertions": [{"category": "symptom", "concept": "cough", "polarity": "present",
                                       "temporality": "current", "certainty": "not_applicable", "experiencer": "patient",
                                       "medication_status": "not_applicable", "dose": "", "route": "", "frequency": "",
                                       "evidence_quote": "reports cough"}], "assessment_summary": "Synthetic."})
    _Fake.replies = [good, "garbage", "garbage", "garbage"]
    notes = [("S1", "History of Present Illness:\nShe reports cough.\n"), ("S2", "History of Present Illness:\nNo fever.\n")]
    recs = extract_many(notes, llm, tmp_path, {"id": "fake"}, workers=1)
    s = summarize_receipts(recs)
    assert s["n_notes"] == 2 and s["n_valid"] == 1 and s["attempt_error_classes"] == {"malformed_json": 3}
    out = json.loads((tmp_path / "outputs" / "S1.json").read_text())
    v = (tmp_path / "views" / "S1.attempt1.txt").read_text()
    a = out["assertions"][0]
    assert v[a["evidence_start"]:a["evidence_end"]] == "reports cough"
    _Fake.replies = [good]
    recs2 = extract_many(notes, llm, tmp_path, {"id": "fake"}, workers=1)
    assert recs2[0].get("resumed") and recs2[1]["status"] == "ok"    # failed note retried, valid note skipped


def test_selective_router_sends_cued_matches_to_llm(fake_server):
    v = "History of Present Illness:\nShe denies chest pain. She reports cough.\n"
    ctx = NoteContext.build("n", v)
    a = [schema.Assertion("E1", "symptom", "chest pain", polarity="present", temporality="current", experiencer="patient"),
         schema.Assertion("E2", "symptom", "cough", polarity="present", temporality="current", experiencer="patient")]
    reply = {"assertion_id": "E1", "label": "contradicted", "polarity": "absent", "temporality": "current",
             "certainty": "not_applicable", "experiencer": "patient", "medication_status": "not_applicable",
             "evidence_passages": [0], "confidence": "high", "reason_code": "negation_mismatch"}
    _Fake.replies = [json.dumps(reply)]
    out = verify_forward("CS", a, ctx, LocalLLM(fake_server, "fake-model"))
    assert out[0]["route"] == "llm" and out[0]["label"] == "contradicted"
    assert out[1]["route"] == "router_accept"


def test_sanitize_tree_rejects_unlisted_keys_and_strings():
    keys = {"n", "by_category", "symptom", "f1", "model"}
    strs = {"gemma-4-12b-it"}
    ok = privacy.sanitize_tree({"n": 3, "model": "gemma-4-12b-it", "by_category": {"symptom": {"f1": 0.5}}}, keys, strs)
    assert ok["by_category"]["symptom"]["f1"] == 0.5
    for bad in ({"note_10001": 1}, {"model": "denies chest pain"}, {"n": [0] * 100}, {"n": float("inf")}):
        with pytest.raises(privacy.SanitizationError):
            privacy.sanitize_tree(bad, keys, strs)
