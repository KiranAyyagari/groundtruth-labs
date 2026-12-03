"""Run models over every certified task in three conditions:
  orig     the certified image                         -> scored against the reference answer
  twin     same question, data edited, answer changes  -> scored against the twin answer
  ablated  evidence redacted                           -> a correct reply means the model guessed/ignored the image
A model is *grounded* on a task only if it answers both orig and twin correctly."""
from __future__ import annotations

import json
from pathlib import Path

from .models import build_prompt, make_model
from .scoring import error_type, is_correct, parse

CONDITIONS = ("orig", "twin", "ablated")
IMAGE_OF = {"orig": "image.png", "twin": "twin.png", "ablated": "ablated.png"}


def load_tasks(run_dir):
    out = []
    for p in sorted((Path(run_dir) / "tasks").glob("gt-*/task.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def evaluate(run_dir, model_specs, limit=None, conditions=CONDITIONS, log=print):
    run = Path(run_dir)
    tasks = load_tasks(run)
    if limit:
        tasks = tasks[:limit]
    res_dir = run / "results"
    res_dir.mkdir(exist_ok=True)
    summaries = {}
    for spec in model_specs:
        model = make_model(spec, tasks, res_dir / "cache")
        rows = []
        for t in tasks:
            for cond in conditions:
                img_bytes = (run / "tasks" / t["id"] / IMAGE_OF[cond]).read_bytes()
                ctx = {"task": t, "condition": cond, "image_bytes": img_bytes, "prompt": build_prompt(t)}
                try:
                    raw = model.answer(ctx)
                    err = None
                except Exception as e:  # network or key problems must not lose earlier rows
                    raw, err = "", repr(e)[:200]
                parsed = parse(t["answer_type"], raw, t["options"] or t["space"].get("options"))
                ref = t["twin"]["answer"] if cond == "twin" else t["answer"]
                ok = is_correct(t["answer_type"], parsed, ref, t["tolerance"])
                row = {"task_id": t["id"], "condition": cond, "raw": raw[-400:], "parsed": parsed, "correct": ok,
                       "error": err}
                if cond == "ablated":
                    row["leak"] = ok  # answered like the original although the evidence is gone
                if not ok and cond != "ablated":
                    row["error_type"] = error_type(t["answer_type"], parsed, ref, t["tolerance"],
                                                   t["twin"]["spec"] if cond == "twin" else t["spec"])
                rows.append(row)
        fname = model.name.replace(":", "_").replace("/", "_")
        with open(res_dir / f"{fname}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        n_ok = sum(r["correct"] for r in rows if r["condition"] == "orig")
        n = sum(1 for r in rows if r["condition"] == "orig")
        summaries[model.name] = {"orig_correct": n_ok, "n": n}
        log(f"  {model.name:<28} original accuracy {n_ok}/{n}")
    return summaries
