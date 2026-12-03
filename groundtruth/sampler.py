"""Seeded spec sampling, question assembly and counterfactual-twin construction."""
from __future__ import annotations

import random

from .common import FLOW_THEMES, PALETTE, PERIODS, THEMES, clone, gap_min, nice_axis
from .templates import TEMPLATES, Ambiguous, base_tol

ENTITY_WORDS = {"retail": ("region", "regions"), "hospital": ("ward", "wards"), "logistics": ("depot", "depots"),
                "energy": ("plant", "plants"), "saas": ("product", "products")}


# ====================================================================== charts
def _pairwise_ok(vals, gap=3):
    s = sorted(vals)
    return all(b - a >= gap for a, b in zip(s, s[1:]))


def spec_valid(spec):
    """Readability constraints every chart spec (original or twin) must satisfy."""
    if spec["family"] == "flow":
        return flow_valid(spec)
    kind, st = spec["kind"], spec["style"]
    ymax = st["ymax"]
    vals, series = spec["values"], spec["series"]
    if kind == "pie":
        v = vals[series[0]]
        return sum(v) == 100 and min(v) >= 6 and _pairwise_ok(v)
    for s in series:
        if not _pairwise_ok(vals[s]):
            return False
        if min(vals[s]) < 0.06 * ymax:
            return False
        if kind != "stacked_bar" and max(vals[s]) > 0.94 * ymax:
            return False
    n = len(spec["categories"])
    if kind == "stacked_bar":
        for i in range(n):
            if sum(vals[s][i] for s in series) > 0.95 * ymax:
                return False
            if st["labeled"] and min(vals[s][i] for s in series) < 0.08 * ymax:
                return False
    if kind == "line":
        for i in range(n):
            col = [vals[s][i] for s in series]
            if not _pairwise_ok(col, gap=int(0.09 * ymax) + 1):
                return False
    return True


def sample_chart_spec(rng, kind, labeled):
    theme = rng.choice(list(THEMES))
    th = THEMES[theme]
    sing, plur = ENTITY_WORDS[theme]
    period_kind = "entity"
    if kind == "line":
        pk = rng.choice(["months", "quarters"])
        n = rng.randint(5, 7)
        cats = PERIODS[pk][:n]
        period_kind = "period"
        sing, plur = "period", "periods"
    else:
        n = rng.randint(4, 6) if kind in ("pie", "stacked_bar") else rng.randint(4, 7)
        cats = rng.sample(th["entities"], n)
    ns = 1 if kind in ("bar", "pie") else rng.choice([2, 3])
    series = ["Share"] if kind == "pie" else (["Total"] if kind == "bar" else rng.sample(th["series"], ns))
    lo, hi = th["scale"]
    for _ in range(200):
        values = {}
        if kind == "pie":
            w = [rng.random() ** 1.4 + 0.3 for _ in range(n)]
            raw = [max(6, int(round(100 * x / sum(w)))) for x in w]
            raw[raw.index(max(raw))] += 100 - sum(raw)
            values["Share"] = raw
            top = 100
        elif kind == "stacked_bar":
            seg_lo, seg_hi = int(lo * 0.5), int(hi * 0.42)
            for s in series:
                values[s] = [rng.randint(seg_lo, seg_hi) for _ in range(n)]
            top = max(sum(values[s][i] for s in series) for i in range(n))
        elif kind == "line":
            for s in series:
                if rng.random() < 0.4:
                    v, cur = [], rng.randint(lo, lo + 25)
                    for _ in range(n):
                        v.append(cur)
                        cur += rng.randint(8, 30)
                else:
                    v = [rng.randint(lo, hi) for _ in range(n)]
                values[s] = v
            top = max(max(v) for v in values.values())
        else:
            for s in series:
                values[s] = [rng.randint(lo, hi) for _ in range(n)]
            top = max(max(v) for v in values.values())
        ymax, ystep = nice_axis(top * 1.12) if kind != "pie" else (100, 25)
        pal = rng.sample(PALETTE, len(PALETTE))
        spec = {
            "family": "chart", "kind": kind, "theme": theme, "period_kind": period_kind,
            "title": (f"{th['metric'].capitalize()} by {'month' if cats[0] in PERIODS['months'] else 'quarter'}"
                      if kind == "line" else
                      (f"Share of {th['metric']} by {sing}" if kind == "pie" else th["title"])),
            "subtitle": "Synthetic benchmark data - GroundTruth Labs",
            "ylabel": f"{th['metric'].capitalize()} ({th['unit']})",
            "legend_title": "Share" if kind == "pie" else "Series",
            "unit": th["unit"], "metric": th["metric"],
            "entity_singular": sing, "entity_plural": plur,
            "categories": cats, "series": series, "values": values,
            "style": {"labeled": labeled, "grid": rng.random() < 0.7, "palette": pal, "fontsize": rng.choice([9, 10, 11]),
                      "ymax": ymax, "ystep": ystep, "startangle": rng.choice(range(0, 360, 15))},
        }
        if spec_valid(spec):
            return spec
    return None


# ====================================================================== flow
def flow_valid(spec):
    nodes = {n["id"]: n for n in spec["nodes"]}
    seen = set()
    outs = {k: 0 for k in nodes}
    ins = {k: 0 for k in nodes}
    for a, b in spec["edges"]:
        if (a, b) in seen or a not in nodes or b not in nodes:
            return False
        seen.add((a, b))
        if nodes[b]["layer"] != nodes[a]["layer"] + 1:
            return False
        outs[a] += 1
        ins[b] += 1
    last = spec["n_layers"] - 1
    for k, n in nodes.items():
        if n["layer"] < last and outs[k] < 1:
            return False
        if n["layer"] > 0 and ins[k] < 1:
            return False
    return True


def sample_flow_spec(rng):
    theme = rng.choice(list(FLOW_THEMES))
    th = FLOW_THEMES[theme]
    L = rng.choice([3, 4, 4, 5])
    rows = [1] + [rng.choice([2, 3]) for _ in range(L - 2)] + [rng.choice([1, 2])]
    proc, dec, end = rng.sample(th["process"], len(th["process"])), rng.sample(th["decision"], len(th["decision"])), \
        rng.sample(th["end"], len(th["end"]))
    nodes, k = [], 1
    for layer in range(L):
        for r in range(rows[layer]):
            if layer == 0:
                t, lab = "start", th["start"][0]
            elif layer == L - 1:
                t, lab = "end", end.pop()
            else:
                t = "decision" if (rng.random() < 0.35 and dec) else "process"
                lab = dec.pop() if t == "decision" else proc.pop()
            nodes.append({"id": f"N{k}", "label": lab, "type": t, "layer": layer, "row": r, "rows_in_layer": rows[layer]})
            k += 1
    for _ in range(100):
        edges = set()
        for layer in range(L - 1):
            src = [n["id"] for n in nodes if n["layer"] == layer]
            dst = [n["id"] for n in nodes if n["layer"] == layer + 1]
            for a in src:
                edges.add((a, rng.choice(dst)))
            for b in dst:
                if not any(e[1] == b and e[0] in src for e in edges):
                    edges.add((rng.choice(src), b))
            for a in src:
                for b in dst:
                    if rng.random() < 0.28:
                        edges.add((a, b))
        spec = {"family": "flow", "kind": "flow", "theme": theme, "title": th["title"],
                "subtitle": "Synthetic process diagram - GroundTruth Labs", "n_layers": L, "nodes": nodes,
                "edges": sorted([list(e) for e in edges]), "style": {"fontsize": 9, "ymax": 6, "labeled": True}}
        if flow_valid(spec) and len(spec["edges"]) >= len(nodes):
            return spec
    return None


# ====================================================================== twins
def _differs(atype, a, b, tol):
    if atype in ("category", "boolean", "integer"):
        return a != b
    return abs(a - b) >= max(2 * tol + 1, 3)


def _mutate_values(spec, tmpl, p, rng):
    s2 = clone(spec)
    ymax = spec["style"]["ymax"]
    inv = tmpl.involved(spec, p)
    if spec["kind"] == "pie":
        cs = spec["categories"]
        a = rng.choice([c for (_, c) in inv]) if inv else rng.choice(cs)
        b = rng.choice([c for c in cs if c != a])
        v = s2["values"]["Share"]
        ia, ib = cs.index(a), cs.index(b)
        d = rng.randint(4, 20) * rng.choice([-1, 1])
        v[ia] += d
        v[ib] -= d
        return s2
    m = min(len(inv), rng.choice([1, 2, 2]))
    for s, c in rng.sample(inv, m):
        i = spec["categories"].index(c)
        if spec["kind"] == "stacked_bar":
            lo = max(int(0.08 * ymax), 6)
            hi = int(0.4 * ymax)
        else:
            lo, hi = int(0.08 * ymax), int(0.88 * ymax)
        s2["values"][s][i] = rng.randint(lo, max(lo + 3, hi))
    return s2


def _mutate_edges(spec, tmpl, p, rng):
    s2 = clone(spec)
    edges = {tuple(e) for e in s2["edges"]}
    nodes = {n["id"]: n for n in s2["nodes"]}
    inv = set(tmpl.involved(spec, p))
    for _ in range(rng.choice([1, 2, 2])):
        pool = [(a, b) for a in nodes for b in nodes if nodes[b]["layer"] == nodes[a]["layer"] + 1
                and (a in inv or b in inv or rng.random() < 0.2)]
        if not pool:
            pool = [(a, b) for a in nodes for b in nodes if nodes[b]["layer"] == nodes[a]["layer"] + 1]
        e = rng.choice(pool)
        edges.symmetric_difference_update({e})
    s2["edges"] = sorted([list(e) for e in edges])
    return s2


def _mutate_types(spec, tmpl, p, rng):
    s2 = clone(spec)
    mid = [n for n in s2["nodes"] if n["type"] in ("process", "decision")]
    for n in rng.sample(mid, min(len(mid), rng.choice([1, 2]))):
        n["type"] = "decision" if n["type"] == "process" else "process"
    return s2


MUTATORS = {"values": _mutate_values, "edges": _mutate_edges, "types": _mutate_types}


def make_twin(spec, tmpl, p, answer, rng, tries=80):
    """A minimally edited copy of the data whose correct answer is different."""
    tol = tmpl.tol(spec, p)
    for _ in range(tries):
        s2 = MUTATORS[tmpl.mutate](spec, tmpl, p, rng)
        if not spec_valid(s2):
            continue
        try:
            a2, d2 = tmpl.solve(s2, p, strict=True)
        except (Ambiguous, ValueError, KeyError, IndexError):
            continue
        if _differs(tmpl.atype, answer, a2, tol):
            return s2, a2, d2
    return None


# ====================================================================== task assembly
def build_task(rng, family, kind, tname, labeled, want_bool=None, max_tries=60):
    """Sample until we get a valid, unambiguous question with a counterfactual twin."""
    tmpl = TEMPLATES[tname]
    for _ in range(max_tries):
        spec = sample_flow_spec(rng) if family == "flow" else sample_chart_spec(rng, kind, labeled)
        if spec is None or not tmpl.applies(spec):
            continue
        p = tmpl.pick(spec, rng)
        if p is None:
            continue
        try:
            ans, deriv = tmpl.solve(spec, p, strict=True)
        except (Ambiguous, ValueError, KeyError, IndexError):
            continue
        if want_bool is not None and tmpl.atype == "boolean" and ans != want_bool:
            continue
        tw = make_twin(spec, tmpl, p, ans, rng)
        if tw is None:
            continue
        s2, a2, d2 = tw
        return {"spec": spec, "template": tname, "params": p, "answer": ans, "derivation": deriv,
                "twin_spec": s2, "twin_answer": a2, "twin_derivation": d2}
    return None


def difficulty(spec, tmpl):
    d = tmpl.base
    if spec["family"] == "chart":
        d += 0 if spec["style"]["labeled"] else 1
        d += 1 if (len(spec["categories"]) >= 6 or len(spec["series"]) >= 3) else 0
    else:
        d += 1 if (spec["n_layers"] >= 5 or len(spec["edges"]) >= 9) else 0
    return max(1, min(5, d))
