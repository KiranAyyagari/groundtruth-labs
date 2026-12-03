"""Answer parsing and scoring. The rules are deliberately explicit so scores are auditable.

number    relaxed accuracy: |pred - ref| <= tolerance (2 percent of the axis range per read value)
integer   exact match after rounding (counts)
boolean   yes/no exact
category  case-insensitive exact match against the option list (longest option contained in the
          reply is accepted if exactly one option is mentioned)
Unparseable replies score 0 and are tagged separately from wrong answers.
"""
from __future__ import annotations

import math
import re

NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?|-?\.\d+")


def extract_final(text: str) -> str:
    if not text:
        return ""
    found = re.findall(r"FINAL\s*:\s*(.+)", text, flags=re.I)
    if found:
        return found[-1].strip().strip("*`\"'")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _norm(s):
    return re.sub(r"[^a-z0-9' ]+", " ", str(s).lower()).strip()


def parse(atype, text, options=None):
    raw = extract_final(text)
    if atype in ("number", "integer"):
        m = NUM.search(raw.replace("$", ""))
        if not m:
            return None
        return float(m.group(0).replace(",", ""))
    if atype == "boolean":
        low = raw.lower()
        if re.match(r"\s*(yes|true|y)\b", low):
            return True
        if re.match(r"\s*(no|false|n)\b", low):
            return False
        has_yes, has_no = re.search(r"\byes\b", low), re.search(r"\bno\b", low)
        if has_yes and not has_no:
            return True
        if has_no and not has_yes:
            return False
        return None
    # category
    r = _norm(raw)
    opts = options or []
    for o in opts:
        if _norm(o) == r:
            return o
    hits = [o for o in opts if _norm(o) and re.search(rf"(?<![a-z0-9]){re.escape(_norm(o))}(?![a-z0-9])", r)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        longest = max(hits, key=len)
        if all(h in longest for h in hits):
            return longest
    return None


def is_correct(atype, parsed, ref, tol=0):
    if parsed is None:
        return False
    if atype == "number":
        return abs(parsed - float(ref)) <= tol
    if atype == "integer":
        return int(round(parsed)) == int(ref)
    if atype == "boolean":
        return bool(parsed) == bool(ref)
    return parsed == ref


def error_type(atype, parsed, ref, tol, spec):
    if parsed is None:
        return "unparseable"
    if atype == "number":
        cells = []
        if spec["family"] == "chart":
            cells = [v for vs in spec["values"].values() for v in vs]
        if any(abs(parsed - v) <= tol for v in cells if abs(v - float(ref)) > tol):
            return "misattribution"      # read a different element
        return "near_miss" if abs(parsed - float(ref)) <= 3 * max(tol, 1) else "magnitude_error"
    if atype == "integer":
        return "off_by_one" if abs(int(round(parsed)) - int(ref)) == 1 else "count_error"
    if atype == "boolean":
        return "flipped_yes_no"
    return "wrong_choice"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
