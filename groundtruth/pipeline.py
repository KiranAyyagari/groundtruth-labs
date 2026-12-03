"""Generate -> certify -> package. One call, one seed, byte-reproducible task packages."""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path

from . import __version__
from .cards import make_card
from .common import sha
from .sampler import build_task, difficulty
from .templates import TEMPLATES, plan_items
from .validate import evidence_ids, validate_task


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def _package(out, tid, task, result, art, seed):
    spec, tmpl, p = task["spec"], TEMPLATES[task["template"]], task["params"]
    d = out / "tasks" / tid
    d.mkdir(parents=True, exist_ok=True)
    art["img"].save(d / "image.png", optimize=True)
    art["twin_img"].save(d / "twin.png", optimize=True)
    art["abl_img"].save(d / "ablated.png", optimize=True)
    lay = art["layout"]
    boxes = []
    for eid in tmpl.highlight(spec, p):
        el = lay["elements"].get(eid)
        if el:
            boxes.append([round(v, 1) for v in el["bbox"]])
            if el.get("label"):
                boxes.append([round(v, 1) for v in el["label"]])
    rec = {
        "id": tid, "seed": seed, "family": spec["family"], "kind": spec["kind"], "theme": spec["theme"],
        "template": task["template"], "reasoning": tmpl.reasoning, "difficulty": difficulty(spec, tmpl),
        "labeled": bool(spec["style"].get("labeled")) if spec["family"] == "chart" else True,
        "question": tmpl.text(spec, p), "answer": task["answer"], "answer_type": tmpl.atype,
        "options": tmpl.options(spec, p), "tolerance": tmpl.tol(spec, p), "space": tmpl.space(spec, p),
        "derivation": task["derivation"], "params": p, "spec": spec, "spec_sha": sha(spec),
        "evidence": evidence_ids(task), "highlight": tmpl.highlight(spec, p), "highlight_boxes": boxes,
        "twin": {"answer": task["twin_answer"], "derivation": task["twin_derivation"], "spec": task["twin_spec"]},
        "files": {"image": "image.png", "twin": "twin.png", "ablated": "ablated.png", "card": "card.png"},
    }
    (d / "task.json").write_text(json.dumps(_jsonable(rec), indent=1), encoding="utf-8")
    (d / "validation.json").write_text(json.dumps(_jsonable(result), indent=1), encoding="utf-8")
    make_card(d)
    return rec


def generate(out_dir, n=60, seed=7, max_attempt_factor=8, log=print):
    out = Path(out_dir)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    plan = plan_items()
    random.Random(seed).shuffle(plan)
    seen, recs, rejects = set(), [], []
    bool_count = Counter()
    attempts, t0 = 0, time.time()
    while len(recs) < n and attempts < n * max_attempt_factor:
        i = attempts
        attempts += 1
        fam, kind, tname = plan[i % len(plan)]
        labeled = ((i // len(plan)) % 2 == 0)
        rng = random.Random(f"{seed}:{i}")
        want = (bool_count[tname] % 2 == 0)
        task = build_task(rng, fam, kind, tname, labeled, want_bool=want)
        if task is None:
            rejects.append({"attempt": i, "item": [fam, kind, tname], "reason": "no_valid_sample"})
            continue
        result, art = validate_task(task, seen)
        if not result["passed"]:
            failed = [c["name"] for c in result["checks"] if c["hard"] and not c["passed"]]
            rejects.append({"attempt": i, "item": [fam, kind, tname], "reason": "failed:" + ",".join(failed),
                            "checks": _jsonable(result["checks"])})
            continue
        if TEMPLATES[tname].atype == "boolean":
            bool_count[tname] += 1
        tid = f"gt-{len(recs) + 1:04d}"
        recs.append(_package(out, tid, task, result, art, f"{seed}:{i}"))
        if len(recs) % 10 == 0:
            log(f"  {len(recs)}/{n} certified ({attempts} attempts, {time.time() - t0:.0f}s)")

    with open(out / "tasks.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(_jsonable({
                "id": r["id"], "image": f"tasks/{r['id']}/image.png", "question": r["question"],
                "answer": r["answer"], "answer_type": r["answer_type"], "options": r["options"],
                "tolerance": r["tolerance"], "reasoning": r["reasoning"], "difficulty": r["difficulty"],
                "family": r["family"], "kind": r["kind"], "template": r["template"],
                "twin_image": f"tasks/{r['id']}/twin.png", "twin_answer": r["twin"]["answer"],
                "ablated_image": f"tasks/{r['id']}/ablated.png"})) + "\n")
    with open(out / "rejects.jsonl", "w", encoding="utf-8") as f:
        for r in rejects:
            f.write(json.dumps(_jsonable(r)) + "\n")

    reasons = Counter(r["reason"] for r in rejects)
    summary = {
        "version": __version__, "seed": seed, "requested": n, "certified": len(recs), "attempts": attempts,
        "rejected": len(rejects), "reject_reasons": dict(reasons),
        "seconds": round(time.time() - t0, 1),
        "coverage": {
            "family": dict(Counter(r["family"] for r in recs)),
            "kind": dict(Counter(r["kind"] for r in recs)),
            "template": dict(Counter(r["template"] for r in recs)),
            "reasoning": dict(Counter(r["reasoning"] for r in recs)),
            "difficulty": dict(sorted(Counter(r["difficulty"] for r in recs).items())),
            "labeled": dict(Counter(str(r["labeled"]) for r in recs)),
            "answer_type": dict(Counter(r["answer_type"] for r in recs)),
            "distinct_questions": len({r["question"] for r in recs}),
            "distinct_structures": len({(r["kind"], r["template"], len(r["spec"].get("categories", r["spec"].get("nodes", []))),
                                         r["labeled"]) for r in recs}),
        },
    }
    write_manifest(out, summary)
    log(f"certified {len(recs)}/{n} in {attempts} attempts; rejected {len(rejects)}: {dict(reasons)}")
    return summary


def write_manifest(out, summary):
    out = Path(out)
    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "card.png") and "results" not in p.parts \
                and "report" not in p.parts:
            files[p.relative_to(out).as_posix()] = sha(p.read_bytes())
    (out / "manifest.json").write_text(json.dumps({**summary, "files": files}, indent=1), encoding="utf-8")


def verify_manifest(out):
    out = Path(out)
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    bad = [k for k, h in man["files"].items() if not (out / k).exists() or sha((out / k).read_bytes()) != h]
    return {"files": len(man["files"]), "mismatched": bad}
