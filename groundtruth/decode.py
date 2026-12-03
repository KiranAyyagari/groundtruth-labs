"""Model-free pixel decoders.

These recover the underlying data *from the image pixels only* (bar heights, marker centres,
wedge areas, box colours, arrow strokes). The reference answer is then recomputed from the
decoded data with the same question program and compared to the spec-derived answer.

What the decoder is allowed to know ("hints", i.e. what any viewer reads from legends and
axis labels): chart kind, category order, series->colour legend, axis maximum, node positions
and labels. It never sees the data values or the edge list. Axes geometry is found in the
pixels (spine detection), not taken from the renderer.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .common import H, NODE_COLORS, W, clone, rgb
from .render import BAR_XLIM, LINE_XLIM, node_center

COLOR_TOL = 14


def _near(arr, col, tol=COLOR_TOL):
    return np.abs(arr.astype(np.int16) - np.array(col, dtype=np.int16)).max(axis=2) <= tol


def strip_hints(spec):
    """What a viewer can read off legends/labels, without the data."""
    h = clone(spec)
    if spec["family"] == "chart":
        h["values"] = {s: [None] * len(spec["categories"]) for s in spec["series"]}
    else:
        h["edges"] = []
        for n in h["nodes"]:
            n["type"] = "?"
    return h


# -------------------------------------------------------------------- frame
def find_frame(arr):
    dark = arr.max(axis=2) < 80
    cs, rs = dark.sum(axis=0), dark.sum(axis=1)
    cols = np.where(cs[: W // 2] >= 0.9 * cs[: W // 2].max())[0]
    rows = np.where(rs >= 0.9 * rs.max())[0]
    xl = float(cols.mean()) + 0.5
    y0 = float(rows.mean()) + 0.5
    # the spine is the contiguous dark run that ends at the baseline (titles may cross the column)
    col = dark[:, int(cols[0])]
    y = int(rows[0])
    while y > 0 and (col[y - 1] or col[y - 2]):
        y -= 1
    top = float(y) + 0.5
    xs = np.where(dark[int(rows[0]), :])[0]
    right = float(xs.max()) + 0.5
    return {"left": xl, "right": right, "top": top, "y0": y0}


def _runs(flags):
    idx = np.where(flags)[0]
    if len(idx) == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[splits + 1]]
    ends = np.r_[idx[splits], idx[-1]]
    return list(zip(starts, ends))


# -------------------------------------------------------------------- charts
def decode_chart(arr, hints):
    kind, cats, series = hints["kind"], hints["categories"], hints["series"]
    pal, ymax = hints["style"]["palette"], hints["style"]["ymax"]
    n = len(cats)
    out = {s: [None] * n for s in series}

    if kind == "pie":
        region = arr[:, : int(0.64 * W)]
        counts = [int(_near(region, rgb(pal[i])).sum()) for i in range(n)]
        gray = int((np.abs(region.astype(np.int16) - 189).max(axis=2) <= 6).sum())
        total = sum(counts) + gray
        for i in range(n):
            out[series[0]][i] = round(100.0 * counts[i] / total, 3) if counts[i] >= 25 else None
        return out

    fr = find_frame(arr)
    left, right, top, y0 = fr["left"], fr["right"], fr["top"], fr["y0"]
    width = right - left
    ppu = (y0 - top) / ymax
    ytop_i, y0_i = int(top) - 1, int(y0) + 1
    x0_i, x1_i = int(left) + 3, int(right)

    for j, s in enumerate(series):
        col = rgb(pal[0] if kind == "bar" else pal[j])
        mask = _near(arr[ytop_i:y0_i, x0_i:x1_i], col)
        if kind == "line":
            for i in range(n):
                xi = int(round(left + (i - LINE_XLIM) / n * width)) - x0_i
                ys = np.where(mask[:, max(0, xi - 1): xi + 2].any(axis=1))[0]
                if len(ys) < 6:
                    continue
                groups = np.split(ys, np.where(np.diff(ys) > 3)[0] + 1)
                g = max(groups, key=len)
                if len(g) < 6:
                    continue
                yc = ytop_i + (g.min() + g.max() + 1) / 2.0
                out[s][i] = round((y0 - yc) / ppu, 3)
            continue
        ns = len(series)
        off = ((j - (ns - 1) / 2) * (0.78 / ns)) if kind == "grouped_bar" else 0.0
        best = {}
        for a, b in _runs(mask.any(axis=0)):
            if b - a + 1 < 4:
                continue
            xc = x0_i + (a + b + 1) / 2.0
            idx = int(round((xc - left) / width * n + BAR_XLIM - off))
            if not 0 <= idx < n:
                continue
            sub = mask[:, a: b + 1]
            tops = np.array([np.argmax(sub[:, c]) for c in range(sub.shape[1])])
            bots = np.array([sub.shape[0] - 1 - np.argmax(sub[::-1, c]) for c in range(sub.shape[1])])
            t, bt = ytop_i + float(np.median(tops)), ytop_i + float(np.median(bots))
            val = (y0 - t) / ppu if kind != "stacked_bar" else (bt + 1 - t) / ppu
            if idx not in best or (b - a) > best[idx][0]:
                best[idx] = (b - a, round(val, 3))
        for idx, (_, v) in best.items():
            out[s][idx] = v
    return out


# -------------------------------------------------------------------- flow
def _components(coarse):
    h, w = coarse.shape
    seen = np.zeros_like(coarse, dtype=bool)
    comps = []
    for r in range(h):
        for c in range(w):
            if coarse[r, c] and not seen[r, c]:
                q, cells = deque([(r, c)]), []
                seen[r, c] = True
                while q:
                    y, x = q.popleft()
                    cells.append((y, x))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < h and 0 <= xx < w and coarse[yy, xx] and not seen[yy, xx]:
                            seen[yy, xx] = True
                            q.append((yy, xx))
                comps.append(cells)
    return comps


def _mass(dark, c, r=9):
    """Count of dark pixels inside a disc of radius r around point c (arrowhead detector)."""
    x0, y0 = int(round(c[0])) - r, int(round(c[1])) - r
    win = dark[max(0, y0): y0 + 2 * r + 1, max(0, x0): x0 + 2 * r + 1]
    yy, xx = np.ogrid[: win.shape[0], : win.shape[1]]
    oy, ox = max(0, y0) - y0, max(0, x0) - x0
    disc = ((xx + ox - r) ** 2 + (yy + oy - r) ** 2) <= r * r
    return int((disc & win).sum())


def decode_flow(arr, hints):
    region = arr[:480]
    blobs = []
    for t, hexcol in NODE_COLORS.items():
        m = _near(region, rgb(hexcol))
        coarse = m.reshape(120, 4, 225, 4).any(axis=(1, 3))
        for cells in _components(coarse):
            ys = [c[0] for c in cells]
            xs = [c[1] for c in cells]
            y0, y1, x0, x1 = min(ys) * 4, (max(ys) + 1) * 4, min(xs) * 4, (max(xs) + 1) * 4
            yy, xx = np.where(m[y0:y1, x0:x1])
            if len(yy) < 800:
                continue
            bb = [x0 + xx.min(), y0 + yy.min(), x0 + xx.max() + 1, y0 + yy.max() + 1]
            blobs.append({"type": t, "bbox": bb, "cx": (bb[0] + bb[2]) / 2, "cy": (bb[1] + bb[3]) / 2})

    # identify blobs with hinted node slots by position
    L = hints["n_layers"]
    slots = {nd["id"]: node_center(nd, L) for nd in hints["nodes"]}
    ident, used = {}, set()
    for bi, b in sorted(enumerate(blobs), key=lambda kv: kv[1]["cx"]):
        best = min((nid for nid in slots if nid not in used),
                   key=lambda nid: (slots[nid][0] - b["cx"]) ** 2 + (slots[nid][1] - b["cy"]) ** 2, default=None)
        if best is None:
            continue
        d = ((slots[best][0] - b["cx"]) ** 2 + (slots[best][1] - b["cy"]) ** 2) ** 0.5
        if d < 30:
            ident[best] = b
            used.add(best)

    dark = arr.max(axis=2) < 90
    edges, dir_unverified = [], 0
    ids = list(ident)
    layer_of = {nd["id"]: nd["layer"] for nd in hints["nodes"]}
    for a in ids:
        for b in ids:
            if layer_of[b] != layer_of[a] + 1:
                continue
            u, v = ident[a], ident[b]
            pa = np.array([u["bbox"][2] + 2.0, u["cy"]])
            pb = np.array([v["bbox"][0] - 2.0, v["cy"]])
            hit = 0
            ts = np.linspace(0.12, 0.72, 28)
            for t in ts:
                x, y = pa + (pb - pa) * t
                xi, yi = int(round(x)), int(round(y))
                if dark[max(0, yi - 1): yi + 2, max(0, xi - 1): xi + 2].any():
                    hit += 1
            if hit / len(ts) >= 0.92:
                edges.append([a, b])
                d = (pb - pa) / np.linalg.norm(pb - pa)

                if _mass(dark, pb - 10 * d) < 1.05 * _mass(dark, pa + 10 * d):
                    dir_unverified += 1
    return {"types": {nid: b["type"] for nid, b in ident.items()}, "edges": edges,
            "dir_unverified": dir_unverified, "n_blobs": len(blobs)}


# -------------------------------------------------------------------- facade
def decode_to_spec(arr, hints):
    """Rebuild a spec-shaped dict purely from pixels (+ viewer-readable hints)."""
    s2 = clone(hints)
    if hints["family"] == "chart":
        s2["values"] = decode_chart(arr, hints)
    else:
        d = decode_flow(arr, hints)
        for n in s2["nodes"]:
            n["type"] = d["types"].get(n["id"], "?")
        s2["edges"] = d["edges"]
        s2["_decode"] = {k: d[k] for k in ("dir_unverified", "n_blobs")}
    return s2


def decode_error(spec, decoded):
    """Max absolute error between decoded and true data (charts) / edge+type mismatches (flow)."""
    if spec["family"] == "chart":
        errs, missing = [], 0
        for s in spec["series"]:
            for t, d in zip(spec["values"][s], decoded["values"][s]):
                if d is None:
                    missing += 1
                else:
                    errs.append(abs(t - d))
        return {"max_abs_err": round(max(errs), 3) if errs else None,
                "mean_abs_err": round(float(np.mean(errs)), 3) if errs else None, "missing": missing}
    true_e = {tuple(e) for e in spec["edges"]}
    dec_e = {tuple(e) for e in decoded["edges"]}
    type_bad = sum(1 for a, b in zip(spec["nodes"], decoded["nodes"]) if a["type"] != b["type"])
    return {"edge_mismatch": len(true_e ^ dec_e), "type_mismatch": type_bad,
            "dir_unverified": decoded.get("_decode", {}).get("dir_unverified", 0)}


def decoder_answer(hints, arr, tmpl, params):
    """The model-free solver: pixels -> data -> answer. Returns None if it cannot decide."""
    try:
        sp = decode_to_spec(arr, hints)
        ans, _ = tmpl.solve(sp, params, strict=False)
        return ans
    except Exception:
        return None
