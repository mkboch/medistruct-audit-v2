"""Statistics used by the recheck scoring (independently re-implemented and unit-tested)."""
import math
from collections import Counter

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95):
    """Wilson score interval. Returns (p, lo, hi); (None, None, None) when n == 0."""
    if n == 0:
        return None, None, None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = (z / den) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, max(0.0, centre - half), min(1.0, centre + half)


def rate(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": p, "lo": lo, "hi": hi}


def cohen_kappa(a: list, b: list, cats=None):
    """Unweighted Cohen's kappa over paired labels. None if undefined (expected agreement 1 or no pairs)."""
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return None
    cats = sorted(set(a) | set(b), key=str) if cats is None else cats
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    return None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def agreement(a: list, b: list):
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else None
