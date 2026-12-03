"""Aggregate results into findings.md, charts, summary.json and a browsable gallery."""
from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .cards import make_card
from .evaluate import load_tasks
from .scoring import wilson

CONTROLS = ("harness", "random", "prior", "decoder")
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2", "#9D755D", "#72B7B2", "#FF9DA6"]


def load_results(run):
    res = {}
    for f in sorted((Path(run) / "results").glob("*.jsonl")):
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            res[f.stem.replace("_", ":", 1) if f.stem not in CONTROLS else f.stem] = rows
    return res


def _by_task(rows):
    d = defaultdict(dict)
    for r in rows:
        d[r["task_id"]][r["condition"]] = r
    return d


def pct(k, n):
    return f"{100 * k / n:.1f}%" if n else "n/a"


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * lo:.0f}-{100 * hi:.0f}"


def metrics(tasks, rows):
    bt = _by_task(rows)
    tmap = {t["id"]: t for t in tasks}
    m = {"n": 0, "orig": 0, "twin": 0, "grounded": 0, "leak": 0, "unparsed": 0, "n_abl": 0, "err": 0}
    for tid, conds in bt.items():
        if tid not in tmap or "orig" not in conds:
            continue
        m["n"] += 1
        o, tw = conds["orig"]["correct"], conds.get("twin", {}).get("correct", False)
        m["orig"] += o
        m["twin"] += tw
        m["grounded"] += (o and tw)
        m["unparsed"] += conds["orig"].get("parsed") is None
        m["err"] += bool(conds["orig"].get("error"))
        if "ablated" in conds:
            m["n_abl"] += 1
            m["leak"] += conds["ablated"].get("leak", False)
    return m


def breakdown(tasks, rows, key):
    tmap = {t["id"]: t for t in tasks}
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["condition"] != "orig" or r["task_id"] not in tmap:
            continue
        t = tmap[r["task_id"]]
        k = key(t)
        agg[k][1] += 1
        agg[k][0] += r["correct"]
    return agg


def _save(fig, path):
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=130, facecolor="white", bbox_inches="tight")


def charts(tasks, results, out):
    out.mkdir(exist_ok=True)
    models = list(results)
    reasons = sorted({t["reasoning"] for t in tasks})
    fig = Figure(figsize=(11, 4.8))
    ax = fig.add_subplot(111)
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        bd = breakdown(tasks, results[m], lambda t: t["reasoning"])
        ys = [100 * bd[r][0] / bd[r][1] if bd[r][1] else 0 for r in reasons]
        ax.bar([j + i * w for j in range(len(reasons))], ys, w, label=m, color=COLORS[i % len(COLORS)])
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(reasons))])
    ax.set_xticklabels(reasons)
    ax.set_ylabel("accuracy on certified images (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy by reasoning type")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "accuracy_by_reasoning.png")

    fig = Figure(figsize=(11, 4.8))
    ax = fig.add_subplot(111)
    labels = ["original", "twin", "grounded (both)", "answers redacted image\nlike original"]
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        mm = metrics(tasks, results[m])
        vals = [100 * mm["orig"] / max(1, mm["n"]), 100 * mm["twin"] / max(1, mm["n"]),
                100 * mm["grounded"] / max(1, mm["n"]), 100 * mm["leak"] / max(1, mm["n_abl"])]
        ax.bar([j + i * w for j in range(4)], vals, w, label=m, color=COLORS[i % len(COLORS)])
    ax.set_xticks([j + 0.4 - w / 2 for j in range(4)])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of tasks")
    ax.set_title("Grounding test: right answer for the right reason")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "grounding.png")

    fig = Figure(figsize=(8, 4.4))
    ax = fig.add_subplot(111)
    for i, m in enumerate(models):
        bd = breakdown(tasks, results[m], lambda t: t["difficulty"])
        ds = sorted(bd)
        ax.plot(ds, [100 * bd[d][0] / bd[d][1] for d in ds], marker="o", label=m, color=COLORS[i % len(COLORS)])
    ax.set_xlabel("difficulty (1 easy - 5 hard)")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy versus difficulty")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "difficulty.png")


def gallery(tasks, out):
    cards = []
    for t in tasks:
        cards.append(
            f'<figure data-f="{t["family"]}/{t["kind"]}" data-r="{t["reasoning"]}">'
            f'<a href="../tasks/{t["id"]}/card.png"><img loading="lazy" src="../tasks/{t["id"]}/card.png"></a>'
            f'<figcaption>{html.escape(t["id"])} - {html.escape(t["kind"])} / {html.escape(t["template"])} - '
            f'{html.escape(t["question"])}</figcaption></figure>')
    fam = sorted({f"{t['family']}/{t['kind']}" for t in tasks})
    rea = sorted({t["reasoning"] for t in tasks})
    opts = lambda xs: "".join(f'<option>{x}</option>' for x in xs)
    page = f"""<!doctype html><meta charset="utf-8"><title>GroundTruth Labs gallery</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f5f6f8}}header{{background:#0B1B3A;color:#fff;padding:14px 20px}}
header span{{color:#5EEAD4}}nav{{padding:10px 20px;background:#fff;position:sticky;top:0;border-bottom:1px solid #ddd}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px;padding:16px 20px}}
figure{{margin:0;background:#fff;border:1px solid #ddd;border-radius:8px;overflow:hidden}}img{{width:100%;display:block}}
figcaption{{font-size:12px;padding:8px 10px;color:#334}}</style>
<header><b>GroundTruth <span>Labs</span></b> &nbsp; certified task gallery ({len(tasks)} tasks)</header>
<nav>Family <select id=f><option value="">all</option>{opts(fam)}</select>
Reasoning <select id=r><option value="">all</option>{opts(rea)}</select></nav><main id=m>{''.join(cards)}</main>
<script>const f=document.getElementById('f'),r=document.getElementById('r');
function go(){{document.querySelectorAll('figure').forEach(e=>{{e.style.display=(!f.value||e.dataset.f==f.value)&&(!r.value||e.dataset.r==r.value)?'':'none'}})}}
f.onchange=r.onchange=go</script>"""
    (out / "gallery.html").write_text(page, encoding="utf-8")


def build_report(run_dir, log=print):
    run = Path(run_dir)
    tasks = load_tasks(run)
    results = load_results(run)
    rep = run / "report"
    rep.mkdir(exist_ok=True)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    selft = json.loads((run / "selftest.json").read_text(encoding="utf-8")) if (run / "selftest.json").exists() else None

    # refresh cards with model results
    per_task = {}
    for m, rows in results.items():
        for tid, conds in _by_task(rows).items():
            per_task.setdefault(tid, {})[m] = {"orig": conds["orig"]["correct"], "twin": conds.get("twin", {}).get("correct"),
                                              "leak": conds.get("ablated", {}).get("leak")}
    for t in tasks:
        make_card(run / "tasks" / t["id"], per_task.get(t["id"]))
    gallery(tasks, rep)
    summary = {"manifest": {k: man[k] for k in ("seed", "requested", "certified", "attempts", "rejected", "reject_reasons")},
               "models": {}}
    L = []
    cov = man["coverage"]
    L += ["# Findings", "",
          f"Run: seed {man['seed']}, {man['certified']} certified tasks ({man['attempts']} attempts, "
          f"{man['rejected']} rejected). Each task is evaluated in three conditions (original, counterfactual twin, "
          "redacted evidence), so each model answered 3 x N questions.", "",
          "## 1. Certification evidence", "",
          f"- Families: {cov['family']}; chart kinds / flow: {cov['kind']}",
          f"- Reasoning types: {cov['reasoning']}",
          f"- Difficulty spread: {cov['difficulty']}; values labelled vs read from axis: {cov['labeled']}",
          f"- Distinct question texts: {cov['distinct_questions']} of {man['certified']}; distinct structures "
          f"(kind x template x size x labelling): {cov['distinct_structures']}",
          f"- Rejected at generation: {man['reject_reasons'] or 'none'}"]
    if selft:
        L += ["", "**Fault-injection self-test** (certification must catch deliberately broken tasks):", "",
              "| fault | injected | caught | rate |", "|---|---|---|---|"]
        for k, v in selft["faults"].items():
            L.append(f"| {k} | {v['n']} | {v['detected']} | {pct(v['detected'], v['n'])} |")
        if selft["undetected"]:
            L.append(f"\nUndetected: {selft['undetected'][:10]}")

    L += ["", "## 2. Results", "",
          "| model | original | 95% CI | twin | **grounded** (orig and twin) | redacted image answered like original | unparseable |",
          "|---|---|---|---|---|---|---|"]
    for m, rows in results.items():
        mm = metrics(tasks, rows)
        n = mm["n"]
        summary["models"][m] = {**mm, "orig_acc": mm["orig"] / n if n else None,
                                "grounded_acc": mm["grounded"] / n if n else None}
        L.append(f"| {m} | {pct(mm['orig'], n)} | {ci(mm['orig'], n)} | {pct(mm['twin'], n)} | "
                 f"**{pct(mm['grounded'], n)}** | {pct(mm['leak'], mm['n_abl'])} | {pct(mm['unparsed'], n)} |")
    L += ["", "![grounding](grounding.png)", "![by reasoning](accuracy_by_reasoning.png)", "![difficulty](difficulty.png)", "",
          "### How to read the controls", "",
          "- **harness** returns the reference answer in every condition. It must score 100% original, 100% twin and "
          "100% on the redacted image: the metric correctly exposes a model that ignores the image.",
          "- **random** is the chance floor for each answer space.",
          "- **prior** sees only the question text (leave-one-out majority per template). Because every twin flips the answer, "
          "a text-only guesser cannot be grounded; its score bounds how much of the benchmark is solvable without the image.",
          "- **decoder** is a classical pixel decoder, not a learned model. It recovers the data from pixels and answers; "
          "its high original/twin accuracy and collapse on redacted images show the image alone is sufficient and the "
          "evidence is what carries the answer.", ""]

    L += ["## 3. Strengths and weaknesses by reasoning type", ""]
    real = [m for m in results if m not in CONTROLS]
    focus = real if real else [m for m in results if m in ("random", "prior", "decoder")]
    for m in focus:
        bd = breakdown(tasks, results[m], lambda t: t["reasoning"])
        rows = sorted(((100 * k / n, r, k, n) for r, (k, n) in bd.items() if n >= 3), reverse=True)
        if not rows:
            continue
        L.append(f"**{m}**")
        L.append("- strongest: " + ", ".join(f"{r} {a:.0f}% ({k}/{n})" for a, r, k, n in rows[:2]))
        L.append("- weakest: " + ", ".join(f"{r} {a:.0f}% ({k}/{n})" for a, r, k, n in rows[-2:]))
        fam = breakdown(tasks, results[m], lambda t: t["kind"])
        L.append("- by chart type: " + ", ".join(f"{k} {100 * a / b:.0f}%" for k, (a, b) in sorted(fam.items())))
        lab = breakdown(tasks, results[m], lambda t: "labelled" if t["labeled"] else "read from axis")
        L.append("- by labelling: " + ", ".join(f"{k} {100 * a / b:.0f}%" for k, (a, b) in sorted(lab.items())))
        errs = Counter(r.get("error_type") for r in results[m] if r["condition"] == "orig" and not r["correct"])
        L.append("- error types: " + (", ".join(f"{k} {v}" for k, v in errs.most_common()) or "none"))
        L.append("")
    if not real:
        L += ["> No vision-language model has been run on this release yet; the table above contains the offline controls "
              "only. Run `python -m groundtruth evaluate --run <dir> --models anthropic:<model>,gemini:<model>` "
              "and rebuild this report to add real models.", ""]

    L += ["## 4. Limitations (honest)", "",
          "- Images are synthetic and clean; real-world charts add scan noise, unusual fonts and dense layouts.",
          "- The pixel decoder shares viewer-readable hints (legend colours, category order, axis maximum) and the question "
          "program with the generator; it does not see values or edges. Node label text is not decoded from pixels.",
          "- Evidence ablation on line charts removes a band around each point; neighbouring points still allow interpolation, "
          "which is why leakage is reported, not assumed zero.",
          "- Boolean and two-option questions have a 50% chance level; the grounded metric (original and twin) is the honest "
          "measure for them.",
          "- Numeric answers use relaxed accuracy (2% of the axis range per read value); counts are exact.",
          "- Per-cell sample sizes are small at this release size; confidence intervals are Wilson 95% intervals."]
    (rep / "findings.md").write_text("\n".join(L), encoding="utf-8")
    (rep / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    if results:
        charts(tasks, results, rep)
    log(f"report written to {rep}")
    return summary
