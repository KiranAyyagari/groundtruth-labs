"""Per-task certification. A task ships only if every hard check passes.

Independence of each path (what it shares with the answer's origin):
  spec_solver        origin of the reference answer (spec -> question program).
  pixel_decode       image pixels only -> data -> same question program. Shares the question
                     program and viewer-readable hints (legend, category order, axis max); does
                     NOT see values or edges. Catches render/answer disagreement.
  twin_decode        the same, on the counterfactual twin: the answer must change with the data.
  ablation           with the evidence redacted, the decoder must fail (answer is *in* the image).
  text_leak          the answer must not be printable from the question text alone.
  readability        no overlapping tick/value labels; evidence large enough to see.
"""
from __future__ import annotations

import re

import numpy as np

from .decode import decode_error, decode_to_spec, decoder_answer, strip_hints
from .render import render
from .templates import TEMPLATES, Ambiguous


def answers_match(tmpl, spec, params, ref, got):
    if got is None:
        return False
    if tmpl.atype == "number":
        return abs(float(got) - float(ref)) <= tmpl.tol(spec, params)
    if tmpl.atype == "boolean":
        return bool(got) == bool(ref)
    if tmpl.atype == "integer":
        return int(round(float(got))) == int(ref) if not isinstance(got, str) else False
    return got == ref


def _overlap(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) > 1 and min(a[3], b[3]) - max(a[1], b[1]) > 1


def _any_overlap(boxes):
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _overlap(boxes[i], boxes[j]):
                return True
    return False


def signature(task):
    s = task["spec"]
    key = (task["template"], str(task["params"]), s["family"], s.get("kind"))
    data = (s.get("values") or s.get("edges"), s.get("categories"))
    return str(key) + str(data)


def check(name, passed, detail=None, hard=True):
    return {"name": name, "passed": bool(passed), "hard": hard, "detail": detail}


def evidence_ids(task):
    tmpl = TEMPLATES[task["template"]]
    return tmpl.evidence(task["spec"], task["params"])


def validate_task(task, seen=None):
    """Returns (result, artifacts). artifacts hold the rendered images for the writer."""
    spec, tw = task["spec"], task["twin_spec"]
    tmpl = TEMPLATES[task["template"]]
    p, ref, tref = task["params"], task["answer"], task["twin_answer"]
    checks = []

    # 1. spec solver: recompute under strict margins
    try:
        a, _ = tmpl.solve(spec, p, strict=True)
        checks.append(check("spec_solver", answers_match(tmpl, spec, p, ref, a), {"answer": a}))
    except Ambiguous as e:
        checks.append(check("spec_solver", False, str(e)))

    ev = evidence_ids(task)
    img, lay = render(spec)
    timg, tlay = render(tw)
    aimg, _ = render(spec, mask_ids=ev)
    arr, tarr, aarr = np.asarray(img), np.asarray(timg), np.asarray(aimg)

    # 2. readability
    ticks_bad = _any_overlap(lay["ticklabels"]) if lay["ticklabels"] else False
    labels_bad = _any_overlap(lay["label_boxes"]) if lay["label_boxes"] else False
    ev_ok = all(i in lay["elements"] for i in ev)
    min_area = min((((lay["elements"][i]["bbox"][2] - lay["elements"][i]["bbox"][0]) *
                     (lay["elements"][i]["bbox"][3] - lay["elements"][i]["bbox"][1])) for i in ev if i in lay["elements"]),
                   default=0)
    checks.append(check("readability", (not ticks_bad) and (not labels_bad) and ev_ok and min_area >= 60,
                        {"tick_overlap": ticks_bad, "label_overlap": labels_bad, "evidence_found": ev_ok,
                         "min_evidence_area_px": round(min_area, 1)}))

    # 3. pixel decode of the original image
    hints = strip_hints(spec)
    dec = decode_to_spec(arr, hints)
    err = decode_error(spec, dec)
    got = decoder_answer(hints, arr, tmpl, p)
    checks.append(check("pixel_decode", answers_match(tmpl, spec, p, ref, got),
                        {"decoded_answer": _plain(got), "reference": _plain(ref), "decode_error": _plain(err)}))

    # 4. counterfactual twin: decoded answer follows the data and differs from the original
    thints = strip_hints(tw)
    tgot = decoder_answer(thints, tarr, tmpl, p)
    differs = not answers_match(tmpl, spec, p, ref, tref) if tmpl.atype != "category" else ref != tref
    checks.append(check("twin_decode", answers_match(tmpl, tw, p, tref, tgot) and differs,
                        {"twin_reference": _plain(tref), "twin_decoded": _plain(tgot), "answers_differ": bool(differs)}))

    # 5. evidence ablation: the decoder must not still produce the reference answer
    agot = decoder_answer(hints, aarr, tmpl, p)
    leak = answers_match(tmpl, spec, p, ref, agot)
    space2 = tmpl.atype == "boolean" or (tmpl.atype == "category" and len(tmpl.options(spec, p) or []) <= 2)
    checks.append(check("ablation", (not leak) or space2,
                        {"decoder_on_ablated": _plain(agot), "still_correct": bool(leak), "chance_level_ok": bool(space2)},
                        hard=not space2))

    # 6. answer is not printable from the question alone
    q = tmpl.text(spec, p)
    leaked = False
    if tmpl.atype in ("number", "integer"):
        leaked = re.search(rf"(?<![\d.]){re.escape(str(ref))}(?![\d.])", q) is not None
    elif tmpl.atype == "category" and tmpl.name not in ("compare",):
        leaked = str(ref).lower() in q.lower()
    checks.append(check("text_leak", not leaked, {"question": q}))

    # 7. de-duplication across the batch
    sig = signature(task)
    dup = bool(seen is not None and sig in seen)
    if seen is not None:
        seen.add(sig)
    checks.append(check("unique", not dup))

    hard_ok = all(c["passed"] for c in checks if c["hard"])
    result = {"passed": hard_ok, "checks": checks}
    art = {"img": img, "layout": lay, "twin_img": timg, "twin_layout": tlay, "abl_img": aimg}
    return result, art


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (np.floating,)):
        return round(float(x), 3)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float):
        return round(x, 3)
    return x
