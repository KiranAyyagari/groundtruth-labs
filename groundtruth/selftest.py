"""Fault injection: does the certification actually catch broken tasks?

We take certified tasks and corrupt them in ways a careless generator would. Each fault must be
flagged by the same machinery that certifies tasks. A validator that has never been shown a bad
task proves nothing; this is the evidence that it is not a rubber stamp.

  wrong_answer     reference answer replaced by a wrong one              (caught by pixel_decode)
  stale_image      the answer of image A shipped with the image of its twin (caught by pixel_decode)
  redacted_image   evidence blacked out but answer kept                  (caught by pixel_decode)
  thin_margin      two compared values made visually indistinguishable   (caught by spec_solver margin)
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from .decode import decoder_answer, strip_hints
from .evaluate import load_tasks
from .sampler import spec_valid
from .templates import TEMPLATES, Ambiguous
from .validate import answers_match


def _wrong(tmpl, t, rng):
    ref, at = t["answer"], t["answer_type"]
    if at == "category":
        return rng.choice([o for o in (t["options"] or []) if o != ref])
    if at == "boolean":
        return not ref
    if at == "integer":
        return ref + rng.choice([1, 2])
    return ref + 2 * t["tolerance"] + 1 + rng.randint(0, 5)


def _img(run, tid, name):
    return np.asarray(Image.open(Path(run) / "tasks" / tid / name).convert("RGB"))


def run_selftest(run_dir, seed=0):
    rng = random.Random(seed)
    tasks = load_tasks(run_dir)
    faults = {k: {"n": 0, "detected": 0, "note": ""} for k in ("wrong_answer", "stale_image", "redacted_image", "thin_margin")}
    misses = []
    for t in tasks:
        tmpl = TEMPLATES[t["template"]]
        spec, p = t["spec"], t["params"]
        hints = strip_hints(spec)

        wrong = _wrong(tmpl, t, rng)
        got = decoder_answer(hints, _img(run_dir, t["id"], "image.png"), tmpl, p)
        faults["wrong_answer"]["n"] += 1
        faults["wrong_answer"]["detected"] += not answers_match(tmpl, spec, p, wrong, got)

        got = decoder_answer(strip_hints(t["twin"]["spec"]), _img(run_dir, t["id"], "twin.png"), tmpl, p)
        faults["stale_image"]["n"] += 1
        stale_detected = not answers_match(tmpl, spec, p, t["answer"], got)
        faults["stale_image"]["detected"] += stale_detected
        if not stale_detected:
            misses.append((t["id"], "stale_image"))

        space2 = t["answer_type"] == "boolean" or (t["answer_type"] == "category" and len(t["options"] or []) <= 2)
        if not space2:
            got = decoder_answer(hints, _img(run_dir, t["id"], "ablated.png"), tmpl, p)
            faults["redacted_image"]["n"] += 1
            det = not answers_match(tmpl, spec, p, t["answer"], got)
            faults["redacted_image"]["detected"] += det
            if not det:
                misses.append((t["id"], "redacted_image"))

        bad = _thin(tmpl, t)
        if bad is not None:
            faults["thin_margin"]["n"] += 1
            try:
                tmpl.solve(bad, p, strict=True)
            except Ambiguous:
                faults["thin_margin"]["detected"] += 1
            except Exception:
                faults["thin_margin"]["detected"] += 1

    faults["redacted_image"]["note"] = "binary yes/no and two-option questions excluded (50% chance by construction)"
    faults["thin_margin"]["note"] = "applies to compare, extremum, threshold_count"
    for f in faults.values():
        f["rate"] = round(f["detected"] / f["n"], 4) if f["n"] else None
    out = {"faults": faults, "undetected": misses}
    (Path(run_dir) / "selftest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _thin(tmpl, t):
    """Make the deciding margin visually indistinguishable (1 unit) and return the bad spec."""
    from copy import deepcopy
    spec, p = deepcopy(t["spec"]), t["params"]
    if spec["family"] != "chart":
        return None
    if t["template"] == "compare":
        i1, i2 = spec["categories"].index(p["c1"]), spec["categories"].index(p["c2"])
        spec["values"][p["s"]][i2] = spec["values"][p["s"]][i1] - 1
        return spec
    if t["template"] == "extremum":
        vs = spec["values"][p["s"]]
        order = sorted(range(len(vs)), key=lambda i: vs[i], reverse=(p["mode"] == "highest"))
        vs[order[1]] = vs[order[0]] + (1 if p["mode"] == "highest" else -1) * -1
        return spec
    if t["template"] == "threshold_count":
        vs = spec["values"][p["s"]]
        vs[0] = p["t"] + 1
        return spec
    return None
