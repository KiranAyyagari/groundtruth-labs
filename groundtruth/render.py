"""Deterministic renderers. Every image is drawn from a spec dict; nothing is hand-edited.

render(spec, mask_ids=None) -> (PIL.Image, layout)
  layout["elements"][element_id] = {bbox, color, mode, label}
  Element ids are the contract between questions (evidence), cards (highlights),
  evidence ablation (masking) and the decoders.
"""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from PIL import Image

from .common import GRAY, H, NODE_COLORS, W, rgb

AXES_RECT_MULTI = (0.095, 0.20, 0.68, 0.64)
AXES_RECT_SINGLE = (0.095, 0.20, 0.86, 0.64)
PIE_RECT = (0.03, 0.08, 0.60, 0.80)
BAR_XLIM = -0.6
LINE_XLIM = -0.5

# flow layout constants (pixel coordinates; the flow axes are 1:1 with the image)
NODE_W, NODE_H = 104, 50
FLOW_X0, FLOW_X1 = 90, 810
FLOW_Y0, FLOW_Y1 = 120, 470


def el_id(spec, s, c):
    kind = spec["kind"]
    if kind == "pie":
        return f"slice:{c}"
    if kind == "line":
        return f"pt:{s}:{c}"
    return f"bar:{s}:{c}"


def _box(bb):
    return [float(bb.x0), float(H - bb.y1), float(bb.x1), float(H - bb.y0)]


def _to_image(canvas):
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def apply_mask(arr, layout, ids, tol=30):
    """Redact evidence: recolour the element pixels and its value label to GRAY."""
    for eid in ids:
        el = layout["elements"].get(eid)
        if el is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in el["bbox"]]
        x0, y0 = max(0, x0 - 1), max(0, y0 - 1)
        x1, y1 = min(W, x1 + 2), min(H, y1 + 2)
        sub = arr[y0:y1, x0:x1]
        if el["mode"] == "fill":
            sub[:] = GRAY
        else:
            col = np.array(rgb(el["color"]))
            m = np.abs(sub.astype(int) - col).max(axis=2) <= tol
            sub[m] = GRAY
        lb = el.get("label")
        if lb:
            lx0, ly0, lx1, ly1 = [int(round(v)) for v in lb]
            arr[max(0, ly0 - 1): ly1 + 2, max(0, lx0 - 1): lx1 + 2] = GRAY
    return arr


# ====================================================================== charts
def render_chart(spec, mask_ids=None):
    kind, st = spec["kind"], spec["style"]
    cats, series, vals = spec["categories"], spec["series"], spec["values"]
    n, pal, ymax, fs = len(cats), st["palette"], st["ymax"], st["fontsize"]
    labeled = st["labeled"]
    multi = kind in ("grouped_bar", "stacked_bar", "line")

    fig = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    elements, label_boxes = {}, []

    fig.text(0.04, 0.93, spec["title"], fontsize=fs + 4, fontweight="bold", color="#111111")
    fig.text(0.04, 0.885, spec["subtitle"], fontsize=fs, color="#555555")

    if kind == "pie":
        ax = fig.add_axes(PIE_RECT)
        v = vals[series[0]]
        kw = dict(colors=pal[:n], startangle=st["startangle"], counterclock=False,
                  wedgeprops=dict(edgecolor="white", linewidth=1.5, antialiased=False))
        if labeled:
            wedges, _, autos = ax.pie(v, autopct=lambda p: f"{p:.0f}%", pctdistance=0.74,
                                      textprops=dict(fontsize=fs, color="#111111", fontweight="bold"), **kw)
        else:
            wedges, _ = ax.pie(v, **kw)
            autos = [None] * n
        ax.set_aspect("equal")
        ax.axis("off")
        handles = [Patch(facecolor=pal[i], edgecolor="none", label=cats[i]) for i in range(n)]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.68, 0.46), frameon=False,
                   fontsize=fs + 1, title=spec["legend_title"], title_fontsize=fs + 1)
        canvas.draw()
        for i, w in enumerate(wedges):
            lb = None
            if autos[i] is not None:
                lb = _box(autos[i].get_window_extent(canvas.get_renderer()))
                label_boxes.append(lb)
            elements[f"slice:{cats[i]}"] = {"bbox": _box(w.get_window_extent(canvas.get_renderer())),
                                           "color": pal[i], "mode": "color", "label": lb}
        arr = _to_image(canvas)
        axes_px = [float(PIE_RECT[0] * W), float(H - (PIE_RECT[1] + PIE_RECT[3]) * H),
                   float((PIE_RECT[0] + PIE_RECT[2]) * W), float(H - PIE_RECT[1] * H)]
        layout = {"size": [W, H], "axes": axes_px, "elements": elements, "label_boxes": label_boxes,
                  "ticklabels": [], "ymax": ymax}
        if mask_ids:
            arr = apply_mask(arr, layout, mask_ids)
        return Image.fromarray(arr), layout

    rect = AXES_RECT_MULTI if multi else AXES_RECT_SINGLE
    ax = fig.add_axes(rect)
    xs = np.arange(n)
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax + 1, st["ystep"]))
    ax.tick_params(axis="y", labelsize=fs, length=4, color="black")
    ax.tick_params(axis="x", labelsize=fs, length=4, color="black")
    if st["grid"]:
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.4)
        ax.spines[side].set_color("black")
    ax.set_ylabel(spec["ylabel"], fontsize=fs + 1, color="#222222")

    texts = {}
    if kind == "bar":
        s = series[0]
        ax.set_xlim(BAR_XLIM, n + BAR_XLIM)
        rects = ax.bar(xs, vals[s], width=0.62, color=pal[0], edgecolor="none", linewidth=0, antialiased=False)
        for i, r in enumerate(rects):
            elements[f"bar:{s}:{cats[i]}"] = {"r": r, "color": pal[0], "mode": "color"}
            if labeled:
                texts[f"bar:{s}:{cats[i]}"] = ax.text(i, vals[s][i] + 0.012 * ymax, str(vals[s][i]), ha="center",
                                                      va="bottom", fontsize=fs, color="#111111")
    elif kind == "grouped_bar":
        ax.set_xlim(BAR_XLIM, n + BAR_XLIM)
        ns = len(series)
        bw = 0.78 / ns
        for j, s in enumerate(series):
            off = (j - (ns - 1) / 2) * bw
            rects = ax.bar(xs + off, vals[s], width=bw, color=pal[j], edgecolor="none", linewidth=0,
                           antialiased=False)
            for i, r in enumerate(rects):
                elements[f"bar:{s}:{cats[i]}"] = {"r": r, "color": pal[j], "mode": "color"}
                if labeled:
                    texts[f"bar:{s}:{cats[i]}"] = ax.text(i + off, vals[s][i] + 0.012 * ymax, str(vals[s][i]),
                                                          ha="center", va="bottom", fontsize=fs - 1, color="#111111")
    elif kind == "stacked_bar":
        ax.set_xlim(BAR_XLIM, n + BAR_XLIM)
        bottom = np.zeros(n)
        for j, s in enumerate(series):
            rects = ax.bar(xs, vals[s], width=0.62, bottom=bottom, color=pal[j], edgecolor="none", linewidth=0,
                           antialiased=False)
            for i, r in enumerate(rects):
                elements[f"bar:{s}:{cats[i]}"] = {"r": r, "color": pal[j], "mode": "color"}
                if labeled:
                    texts[f"bar:{s}:{cats[i]}"] = ax.text(i, bottom[i] + vals[s][i] / 2, str(vals[s][i]), ha="center",
                                                          va="center", fontsize=fs - 1, color="white",
                                                          fontweight="bold")
            bottom = bottom + np.array(vals[s])
    elif kind == "line":
        ax.set_xlim(LINE_XLIM, n + LINE_XLIM)
        for j, s in enumerate(series):
            ax.plot(xs, vals[s], color=pal[j], linewidth=2.4, marker="o", markersize=9, markeredgecolor=pal[j],
                    markerfacecolor=pal[j], zorder=3)
            for i in range(n):
                elements[f"pt:{s}:{cats[i]}"] = {"color": pal[j], "mode": "color"}
                if labeled:
                    texts[f"pt:{s}:{cats[i]}"] = ax.text(i, vals[s][i] + 0.035 * ymax, str(vals[s][i]), ha="center",
                                                         va="bottom", fontsize=fs - 1, color="#111111", zorder=4)
    rot = 28 if (n >= 6 or max(len(c) for c in cats) > 8) else 0
    ax.set_xticks(xs)
    ax.set_xticklabels(cats, fontsize=fs, rotation=rot, ha="right" if rot else "center")

    if multi:
        if kind == "line":
            handles = [matplotlib.lines.Line2D([0], [0], color=pal[j], lw=2.4, marker="o", markersize=7,
                                               label=series[j]) for j in range(len(series))]
        else:
            handles = [Patch(facecolor=pal[j], edgecolor="none", label=series[j]) for j in range(len(series))]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.80, 0.80), frameon=False, fontsize=fs + 1,
                   title=spec["legend_title"], title_fontsize=fs + 1)

    canvas.draw()
    rend = canvas.get_renderer()
    axbb = ax.get_window_extent(rend)
    axes_px = [float(axbb.x0), float(H - axbb.y1), float(axbb.x1), float(H - axbb.y0)]
    span = n
    for eid, e in list(elements.items()):
        lab = None
        if eid in texts:
            lab = _box(texts[eid].get_window_extent(rend))
            label_boxes.append(lab)
        if kind == "line":
            _, s, c = eid.split(":")
            i = cats.index(c)
            cx = axes_px[0] + (i + 0.5) / span * (axes_px[2] - axes_px[0])
            half = 0.45 / span * (axes_px[2] - axes_px[0])
            elements[eid] = {"bbox": [cx - half, axes_px[1], cx + half, axes_px[3]], "color": e["color"],
                             "mode": "color", "label": lab}
        else:
            elements[eid] = {"bbox": _box(e["r"].get_window_extent(rend)), "color": e["color"], "mode": "color",
                             "label": lab}
    ticklabels = [_box(t.get_window_extent(rend)) for t in ax.get_xticklabels()]
    arr = _to_image(canvas)
    layout = {"size": [W, H], "axes": axes_px, "elements": elements, "label_boxes": label_boxes,
              "ticklabels": ticklabels, "ymax": ymax}
    if mask_ids:
        arr = apply_mask(arr, layout, mask_ids)
    return Image.fromarray(arr), layout


# ====================================================================== flow
def node_center(node, n_layers):
    x = FLOW_X0 + node["layer"] * (FLOW_X1 - FLOW_X0) / max(1, n_layers - 1)
    rows = node["rows_in_layer"]
    y = FLOW_Y0 + (node["row"] + 0.5) * (FLOW_Y1 - FLOW_Y0) / rows
    return x, y


def render_flow(spec, mask_ids=None):
    nodes, edges = spec["nodes"], spec["edges"]
    n_layers = spec["n_layers"]
    fs = spec["style"]["fontsize"]
    fig = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.text(36, 36, spec["title"], fontsize=fs + 5, fontweight="bold", color="#111111", va="center")
    ax.text(36, 66, spec["subtitle"], fontsize=fs, color="#555555", va="center")

    pos, elements = {}, {}
    for nd in nodes:
        pos[nd["id"]] = node_center(nd, n_layers)
    for e in edges:
        (x0, y0), (x1, y1) = pos[e[0]], pos[e[1]]
        a = (x0 + NODE_W / 2, y0)
        b = (x1 - NODE_W / 2, y1)
        arrow = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, linewidth=1.8, color="#222222",
                                shrinkA=0, shrinkB=0, zorder=1)
        ax.add_patch(arrow)
        elements[f"edge:{e[0]}>{e[1]}"] = {"bbox": [min(a[0], b[0]) + 2, min(a[1], b[1]) - 6,
                                                  max(a[0], b[0]) - 2, max(a[1], b[1]) + 6],
                                           "color": "#222222", "mode": "fill", "label": None}
    for nd in nodes:
        x, y = pos[nd["id"]]
        col = NODE_COLORS[nd["type"]]
        ax.add_patch(FancyBboxPatch((x - NODE_W / 2, y - NODE_H / 2), NODE_W, NODE_H,
                                    boxstyle="round,pad=0,rounding_size=6", facecolor=col, edgecolor="#222222",
                                    linewidth=1.2, zorder=2, antialiased=False))
        ax.text(x, y, nd["label"], ha="center", va="center", fontsize=fs - 1, color="white", fontweight="bold",
                zorder=3)
        elements[f"node:{nd['id']}"] = {"bbox": [x - NODE_W / 2, y - NODE_H / 2, x + NODE_W / 2, y + NODE_H / 2],
                                        "color": col, "mode": "fill", "label": None}
    # legend (kept below y=480 so decoders can ignore it)
    lx = 90
    for t, name in (("start", "Start"), ("process", "Step"), ("decision", "Decision"), ("end", "End")):
        ax.add_patch(FancyBboxPatch((lx, 502), 18, 14, boxstyle="square,pad=0", facecolor=NODE_COLORS[t],
                                    edgecolor="#222222", linewidth=1.0, antialiased=False))
        ax.text(lx + 26, 509, name, fontsize=fs, va="center", color="#222222")
        lx += 120
    canvas.draw()
    arr = _to_image(canvas)
    layout = {"size": [W, H], "axes": [0, 0, W, H], "elements": elements, "label_boxes": [], "ticklabels": [],
              "pos": {k: [float(v[0]), float(v[1])] for k, v in pos.items()}}
    if mask_ids:
        arr = apply_mask(arr, layout, mask_ids)
    return Image.fromarray(arr), layout


def render(spec, mask_ids=None):
    if spec["family"] == "flow":
        return render_flow(spec, mask_ids)
    return render_chart(spec, mask_ids)
