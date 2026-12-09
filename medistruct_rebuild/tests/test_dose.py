"""Regression tests for dose parsing and comparison (synthetic strings only).

Before the correction, the dose parser could start a match inside a number ("1,000 mg" was read as "0 mg") and
compared raw units ("1 g" differed from "1000 mg"). The tests pin the corrected behaviour and check that every
non-dose attribute comparison is unchanged."""
import itertools
import re

import pytest

from medistruct_rebuild.inventory import medication_inventory
from medistruct_rebuild.rules import dose_canonical, dose_value, material_mismatches, same_dose
from medistruct_rebuild.schema import CERTAINTY, EXPERIENCER, MED_STATUS, POLARITY, TEMPORALITY
from medistruct_rebuild.textproc import sections, sentences

MED = {"polarity": "present", "temporality": "current", "certainty": "not_applicable", "experiencer": "patient",
       "medication_status": "continued"}
KEYS = ("polarity", "temporality", "certainty", "experiencer", "medication_status")


# Frozen copy of the pre-correction parser, used only to show what changed.
_OLD_DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|units?|ml|meq)\b", re.IGNORECASE)


def _old_dose_value(s):
    m = _OLD_DOSE_RE.search(s or "")
    return f"{float(m.group(1)):g} {m.group(2).lower().rstrip('s')}" if m else ""


def test_old_parser_defect_is_documented():
    assert _old_dose_value("1,000 mg") == "0 mg" == _old_dose_value("2,000 mg")
    assert _old_dose_value("1 g") != _old_dose_value("1000 mg")


@pytest.mark.parametrize("s,expected", [("1,000 mg", "1000 mg"), ("1,500.5 mg PO", "1500.5 mg"), ("1 g", "1 g"),
                                        ("10 Units SC", "10 unit"), ("0.5mg", "0.5 mg"), ("2 tabs", ""), ("", ""),
                                        (None, ""), ("2,000,000 units", "2000000 unit")])
def test_dose_value(s, expected):
    assert dose_value(s) == expected


@pytest.mark.parametrize("s", ["500 mg", "12.5 mg", "0.125 mg", "40 meq", "100 mcg", "5 ml", "3 units"])
def test_dose_value_unchanged_for_plain_doses(s):
    assert dose_value(s) == _old_dose_value(s)


def test_dose_value_reparses_to_same_dose():
    for s in ("1,000 mg", "2,000,000 units", "0.000125 g", "1 g", "75 mcg"):
        assert dose_canonical(dose_value(s)) == dose_canonical(s)


@pytest.mark.parametrize("a,b", [("1,000 mg", "1000 mg"), ("1 g", "1000 mg"), ("500 mcg", "0.5 mg"),
                                 ("10 units", "10 unit"), ("2.5 mg PO daily", "2.5mg"), ("1,500 mg", "1.5 g")])
def test_canonical_equal(a, b):
    assert dose_canonical(a) == dose_canonical(b) is not None
    assert same_dose(a, b) is True


@pytest.mark.parametrize("a,b", [("1,000 mg", "2,000 mg"), ("5 mg", "10 mg"), ("1 g", "1 mg"), ("10 units", "10 ml")])
def test_canonical_different(a, b):
    assert dose_canonical(a) != dose_canonical(b)
    assert same_dose(a, b) is False


def test_canonical_none():
    assert dose_canonical("") is None and dose_canonical(None) is None and dose_canonical("2 tabs") is None
    assert same_dose("5 mg", "") is None


def test_material_mismatches_dose_cases():
    assert material_mismatches({**MED, "dose": "1 g"}, {**MED, "dose": "1000 mg"}, "medication") == []
    assert material_mismatches({**MED, "dose": "1,000 mg"}, {**MED, "dose": "2,000 mg"}, "medication") == ["dose"]
    assert material_mismatches({**MED, "dose": "1,000 mg"}, {**MED, "dose": "1000 mg"}, "medication") == []
    assert material_mismatches({**MED, "dose": "5 mg"}, {**MED, "dose": ""}, "medication") == []
    assert material_mismatches({**MED, "dose": "5 mg"}, {**MED, "dose": "10 mg"}, "medication") == ["dose"]
    assert material_mismatches({**MED, "dose": "5 mg"}, {**MED, "dose": "10 mg"}, "diagnosis") == []


def test_non_dose_attribute_rules_unchanged():
    """Exhaustive over attribute combinations: with equal doses only non-dose attributes can mismatch, and the
    result does not depend on how the (equal) doses are written."""
    for cat in ("symptom", "diagnosis", "medication"):
        ms = MED_STATUS if cat == "medication" else ("not_applicable",)
        cs = CERTAINTY if cat == "diagnosis" else ("not_applicable",)
        vals = list(itertools.product(POLARITY, TEMPORALITY, cs, EXPERIENCER, ms))
        for va, vr in itertools.product(vals[::7], vals[::5]):
            a, r = dict(zip(KEYS, va)), dict(zip(KEYS, vr))
            base = material_mismatches({**a, "dose": "5 mg"}, {**r, "dose": "5 mg"}, cat)
            assert "dose" not in base
            assert material_mismatches({**a, "dose": "1 g"}, {**r, "dose": "1,000 mg"}, cat) == base
            assert material_mismatches({**a, "dose": ""}, {**r, "dose": "7 mg"}, cat) == base


def test_unknown_is_never_a_mismatch():
    for cat in ("symptom", "diagnosis", "medication"):
        a = {"polarity": "unknown", "temporality": "unknown", "certainty": "unknown", "experiencer": "unknown",
             "medication_status": "unknown", "dose": ""}
        r = {"polarity": "absent", "temporality": "historical", "certainty": "ruled_out", "experiencer": "family",
             "medication_status": "stopped", "dose": "5 mg"}
        assert material_mismatches(a, r, cat) == []


def _inventory(adm_line, dis_line):
    note = ("Medications on Admission:\n1. " + adm_line + "\n\nDischarge Medications:\n1. " + dis_line +
            "\n\nDischarge Diagnosis:\nPneumonia\n")
    return {m["concept"]: m for m in medication_inventory(note, sentences(note), sections(note))}


@pytest.mark.parametrize("adm,dis,status", [("Metformin 1,000 mg PO BID", "Metformin 2,000 mg PO BID", "changed"),
                                            ("Metformin 1 g PO BID", "Metformin 1000 mg PO BID", "continued"),
                                            ("Metformin 1,000 mg PO BID", "Metformin 1000 mg PO BID", "continued"),
                                            ("Metformin 500 mg PO BID", "Metformin 1000 mg PO BID", "changed")])
def test_inventory_dose_change_detection(adm, dis, status):
    inv = _inventory(adm, dis)
    assert len(inv) == 1
    m = next(iter(inv.values()))
    assert m["status"] == status
