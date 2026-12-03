"""Task cards: one image per task showing the chart, the question, the answer with its derivation,
the evidence highlighted, and the proof of validation. The model never sees the card (that would
leak the answer); models are given image.png, twin.png and ablated.png only."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

NAVY, TEAL, RED, GREEN, GRAY, AMBER = "#0B1B3A", "#14B8A6", "#E11D48", "#059669", "#6B7280", "#FBBF24"

CHECK_LABELS = {
    "spec_solver": "Answer computed from the data spec (no model)",
    "readability": "Readable: no overlapping labels, evidence visible",
    "pixel_decode": "Independent pixel decoder re-derives the same answer",
    "twin_decode": "Counterfactual twin: edit data, answer changes, decoder follows",
    "ablation": "Evidence redacted: decoder can no longer answer",
    "text_leak": "Answer not recoverable from the question text",
    "unique": "Not a duplicate of an earlier task",
}


def _fmt(task, v):
    if task["answer_type"] == "boolean":
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def make_card(task_dir, results=None):
    d = Path(task_dir)
    task = json.loads((d / "task.json").read_text(encoding="utf-8"))
    val = json.loads((d / "validation.json").read_text(encoding="utf-8"))
    img, twin, abl = (Image.open(d / n).convert("RGB") for n in ("image.png", "twin.png", "ablated.png"))

    fig = Figure(figsize=(16, 9), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)

    # header
    fig.add_artist(Rectangle((0, 0.93), 1, 0.07, transform=fig.transFigure, facecolor=NAVY, edgecolor="none"))
    fig.text(0.015, 0.965, "GroundTruth Labs", color="white", fontsize=17, fontweight="bold", va="center")
    fig.text(0.19, 0.965, f"{task['id']}   |   {task['family']}/{task['kind']}   |   {task['template']}   |   "
             f"{task['reasoning']}   |   difficulty {task['difficulty']}/5   |   "
             f"{'values labelled' if task['labeled'] else 'read from axis'}",
             color="#CBD5E1", fontsize=11, va="center")
    ok = val["passed"]
    fig.text(0.985, 0.965, "CERTIFIED" if ok else "REJECTED", color=TEAL if ok else RED, fontsize=15,
             fontweight="bold", ha="right", va="center")

    # main image with evidence highlighted
    ax = fig.add_axes([0.012, 0.335, 0.575, 0.575])
    ax.imshow(img)
    ax.axis("off")
    for bb in task["highlight_boxes"]:
        ax.add_patch(Rectangle((bb[0] - 2, bb[1] - 2), bb[2] - bb[0] + 4, bb[3] - bb[1] + 4, fill=False,
                               edgecolor=RED, linewidth=2.2, linestyle=(0, (4, 2))))
    fig.text(0.012, 0.915, "Evaluation image (red dashes = evidence used by the answer; models never see them)",
             fontsize=9, color=GRAY, va="bottom")

    # twin + ablated thumbnails
    for k, (im, cap) in enumerate(((twin, f"Counterfactual twin: data edited -> answer = {_fmt(task, task['twin']['answer'])}"),
                                   (abl, "Evidence redacted: image no longer supports the answer"))):
        a = fig.add_axes([0.012 + k * 0.2915, 0.035, 0.2835, 0.255])
        a.imshow(im)
        a.axis("off")
        fig.text(0.012 + k * 0.2915, 0.295, cap, fontsize=9, color=GRAY, va="bottom")

    # right column
    x = 0.605
    fig.text(x, 0.895, "QUESTION", fontsize=10, color=GRAY, fontweight="bold", va="top")
    fig.text(x, 0.872, "\n".join(textwrap.wrap(task["question"], 46)), fontsize=14, color=NAVY, va="top",
             fontweight="bold")
    fig.text(x, 0.735, "REFERENCE ANSWER", fontsize=10, color=GRAY, fontweight="bold", va="top")
    tol = f"  (accepted within +/-{task['tolerance']})" if task["answer_type"] == "number" else ""
    fig.text(x, 0.712, f"{_fmt(task, task['answer'])}{tol}", fontsize=24, color=GREEN, fontweight="bold", va="top")
    fig.text(x, 0.640, "DERIVATION (from the data spec)", fontsize=10, color=GRAY, fontweight="bold", va="top")
    fig.text(x, 0.618, "\n".join(textwrap.wrap(task["derivation"], 80)[:3]), fontsize=10.5, color="#111827", va="top",
             family="monospace")

    fig.text(x, 0.535, "PROOF OF VALIDATION", fontsize=10, color=GRAY, fontweight="bold", va="top")
    y = 0.512
    for c in val["checks"]:
        mark = "✓" if c["passed"] else ("✗" if c["hard"] else "~")
        col = GREEN if c["passed"] else (RED if c["hard"] else AMBER)
        fig.text(x, y, mark, fontsize=13, color=col, fontweight="bold", va="top")
        fig.text(x + 0.018, y, CHECK_LABELS.get(c["name"], c["name"]), fontsize=10.5, color="#111827", va="top")
        det = c.get("detail") or {}
        extra = ""
        if c["name"] == "pixel_decode":
            de = det.get("decode_error", {})
            got = det.get("decoded_answer")
            extra = f"decoded {got}" + (f", max data error {de['max_abs_err']}" if de.get("max_abs_err") is not None else "")
        elif c["name"] == "twin_decode":
            extra = f"twin answer {det.get('twin_reference')} -> decoded {det.get('twin_decoded')}"
        elif c["name"] == "ablation":
            extra = f"decoder on redacted image: {det.get('decoder_on_ablated')}"
        if extra:
            fig.text(x + 0.018, y - 0.0185, extra, fontsize=8.5, color=GRAY, va="top")
        y -= 0.046

    if results:
        fig.text(x, 0.178, "MODEL RESULTS", fontsize=10, color=GRAY, fontweight="bold", va="top")
        fig.text(x + 0.20, 0.178, "original", fontsize=9, color=GRAY, va="top")
        fig.text(x + 0.26, 0.178, "twin", fontsize=9, color=GRAY, va="top")
        fig.text(x + 0.30, 0.178, "redaction leak", fontsize=9, color=GRAY, va="top")
        yy = 0.152
        for m, r in list(results.items())[:6]:
            fig.text(x, yy, m, fontsize=9.5, color="#111827", va="top")
            fig.text(x + 0.215, yy, "✓" if r.get("orig") else "✗", fontsize=11,
                     color=GREEN if r.get("orig") else RED, va="top", fontweight="bold")
            fig.text(x + 0.268, yy, "✓" if r.get("twin") else "✗", fontsize=11,
                     color=GREEN if r.get("twin") else RED, va="top", fontweight="bold")
            leak = r.get("leak")
            fig.text(x + 0.31, yy, "yes (guess)" if leak else "no", fontsize=9.5,
                     color=AMBER if leak else GREEN, va="top")
            yy -= 0.026
    fig.text(0.985, 0.012, f"spec sha {task['spec_sha'][:12]}   seed {task['seed']}", fontsize=8, color=GRAY,
             ha="right")
    out = d / "card.png"
    fig.savefig(out, dpi=100, facecolor="white")
    return out
