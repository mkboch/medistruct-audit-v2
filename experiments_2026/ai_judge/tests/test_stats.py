"""Tests for the AI-judge statistics (synthetic values only; no restricted data needed).

run: python -m pytest -q experiments_2026/ai_judge/tests
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stats_util import agreement, cohen_kappa, rate, wilson  # noqa: E402


def confirms_flag(verdict):
    """Mapping used by score_rr.py: a BCSV flag is judge-confirmed unless the judge says Supported."""
    if verdict not in ("Supported", "Contradicted", "Not in passages", "Unclear"):
        raise ValueError(verdict)
    return verdict != "Supported"


def test_wilson_newcombe_1998_example():
    p, lo, hi = wilson(81, 263)                        # Newcombe (1998) Stat Med 17:857, method 3
    assert round(lo, 4) == 0.2553 and round(hi, 4) == 0.3662


def test_wilson_edges():
    assert wilson(0, 0) == (None, None, None)
    p, lo, hi = wilson(0, 20)
    assert p == 0 and lo == 0 and 0.16 < hi < 0.17
    p, lo, hi = wilson(20, 20)
    assert p == 1 and hi == 1 and 0.83 < lo < 0.84
    assert rate(3, 4)["n"] == 4


def test_reported_intervals():
    """The intervals reported in the paper (Table ai_judge) follow from the counts."""
    for k, n, lo, hi in ((120, 150, 0.729, 0.856), (88, 150, 0.507, 0.662), (9, 50, 0.098, 0.308),
                         (4, 50, 0.032, 0.188)):
        _, a, b = wilson(k, n)
        assert (round(a, 3), round(b, 3)) == (lo, hi)


def test_kappa_known_values():
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15   # 2x2: 20, 5 / 10, 15 -> kappa 0.4
    assert abs(cohen_kappa(a, b) - 0.4) < 1e-12
    assert cohen_kappa(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None
    assert agreement(a, b) == 0.7


def test_flag_mapping():
    assert confirms_flag("Contradicted") and confirms_flag("Not in passages") and confirms_flag("Unclear")
    assert not confirms_flag("Supported")
    with pytest.raises(ValueError):
        confirms_flag(None)
