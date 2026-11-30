"""Allowlist sanitiser for results leaving the restricted environment.

Only values explicitly permitted by a spec pass. Strings are allowed only from closed enumerations;
free text, note identifiers, offsets lists, quotes and anything unexpected raise `SanitizationError`.
A denylist is deliberately not used as the primary control.

Spec language
  "num"            int/float/None (bool rejected)
  "int"            int (bool rejected)
  ("enum", set)    one of the listed strings
  ("list", spec)   list whose items satisfy spec
  {key: spec}      dict with exactly these optional keys
  ("map", keyspec, valspec)  dict whose keys satisfy keyspec (an enum) and values valspec
"""
from __future__ import annotations

import json
import math

from .schema import CATEGORIES, FORWARD_LABELS, REASON_CODES, REVERSE_LABELS


class SanitizationError(ValueError):
    pass


def _fail(path, msg):
    # never echo the offending value
    raise SanitizationError(f"{'/'.join(map(str, path)) or '<root>'}: {msg}")


def sanitize(obj, spec, path=()):
    if spec == "num":
        if obj is None:
            return None
        if isinstance(obj, bool) or not isinstance(obj, (int, float)):
            _fail(path, "expected number")
        if isinstance(obj, float) and not math.isfinite(obj):
            _fail(path, "non-finite number")
        return round(obj, 6) if isinstance(obj, float) else obj
    if spec == "int":
        if isinstance(obj, bool) or not isinstance(obj, int):
            _fail(path, "expected int")
        return obj
    if isinstance(spec, tuple) and spec[0] == "enum":
        if not isinstance(obj, str) or obj not in spec[1]:
            _fail(path, "string not in allowed enumeration")
        return obj
    if isinstance(spec, tuple) and spec[0] == "list":
        if not isinstance(obj, list):
            _fail(path, "expected list")
        if len(obj) > 10000:
            _fail(path, "list too long")
        return [sanitize(x, spec[1], path + (i,)) for i, x in enumerate(obj)]
    if isinstance(spec, tuple) and spec[0] == "map":
        if not isinstance(obj, dict):
            _fail(path, "expected mapping")
        out = {}
        for k, v in obj.items():
            kk = sanitize(k, spec[1], path + ("<key>",))
            out[kk] = sanitize(v, spec[2], path + (kk,))
        return out
    if isinstance(spec, dict):
        if not isinstance(obj, dict):
            _fail(path, "expected object")
        extra = [k for k in obj if k not in spec]
        if extra:
            _fail(path, f"{len(extra)} unexpected key(s)")
        return {k: sanitize(v, spec[k], path + (k,)) for k, v in obj.items()}
    _fail(path, "invalid spec")


# --------------------------------------------------------------------- reusable specs
PRF = {"tp": "int", "fp": "int", "fn": "int", "precision": "num", "recall": "num", "f1": "num"}
CI = {"point": "num", "lo": "num", "hi": "num", "n_units": "int", "unit": ("enum", {"note", "task", "patient"}),
      "n_boot": "int", "seed": "int"}
LAT = {"n": "int", "mean": "num", "median": "num", "p90": "num", "p99": "num", "max": "num"}
CAT_ENUM = ("enum", set(CATEGORIES))
SYSTEM_ENUM = ("enum", {"A", "B", "C", "CS", "D", "E", "F", "C_batch", "C_oracle_inventory", "CS_oracle_inventory",
                        "B_oracle_inventory", "A_oracle_inventory"})
ERR_ENUM = ("enum", {"none", "synonym", "negation_flip", "certainty_flip", "temporality_flip", "experiencer_flip",
                     "med_status_flip", "dose_change", "hallucination", "conflict"})
ATTR_ENUM = ("enum", {"polarity", "temporality", "certainty", "experiencer", "medication_status", "medication_on_off"})
LABEL_ENUM = ("enum", set(FORWARD_LABELS) | set(REVERSE_LABELS) | {"not_flagged"})
ROUTE_ENUM = ("enum", {"lexical", "rule", "llm", "llm_failed", "llm_batch", "llm_batch_missing", "router_accept"})


def model_enum(allowed_models) -> tuple:
    return ("enum", set(allowed_models))


def write_sanitized(obj, spec, path) -> None:
    clean = sanitize(obj, spec)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=1, sort_keys=True)


def sanitize_tree(obj, allowed_keys: set, allowed_strings: set, path=(), depth: int = 0):
    """Generic allowlist sanitiser for nested aggregate summaries: every dict key must be in allowed_keys,
    every string value in allowed_strings, numbers must be finite, lists may hold only numbers (<= 64 items)
    or allowed strings. Raises SanitizationError otherwise (never echoing the value)."""
    if depth > 12:
        _fail(path, "nesting too deep")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return sanitize(obj, "num", path)
    if isinstance(obj, str):
        if obj not in allowed_strings:
            _fail(path, "string not in allowlist")
        return obj
    if isinstance(obj, list):
        if len(obj) > 64:
            _fail(path, "list too long for an aggregate")
        return [sanitize_tree(x, allowed_keys, allowed_strings, path + (i,), depth + 1) for i, x in enumerate(obj)]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str) or k not in allowed_keys:
                _fail(path, "key not in allowlist")
            out[k] = sanitize_tree(v, allowed_keys, allowed_strings, path + (k,), depth + 1)
        return out
    _fail(path, "unsupported type")
