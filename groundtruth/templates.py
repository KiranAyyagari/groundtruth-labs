"""Question templates. Each template is a *program*: it picks parameters, renders the question
text, computes the reference answer from the spec (never from a model or an image), names the
evidence elements, and declares how to build a counterfactual twin.

solve(spec, params, strict) raises Ambiguous when the visual margin is too thin to call
(strict=True) -- that is how unreadable or ambiguous questions are rejected.
"""
from __future__ import annotations

from collections import deque

from .common import base_tol, gap_min
from .render import el_id


class Ambiguous(Exception):
    pass


# ------------------------------------------------------------------ helpers
def _val(spec, s, c):
    return spec["values"][s][spec["categories"].index(c)]


def _series_vals(spec, s):
    return list(zip(spec["categories"], spec["values"][s]))


def _multi(spec):
    return len(spec["series"]) > 1


def _of(spec, s):
    return f" for the {s} series" if _multi(spec) else ""


def _unit(spec):
    return "%" if spec["kind"] == "pie" else spec["unit"]


def _prep(spec):
    return "in" if spec["period_kind"] == "period" else "for"


def _metric(spec):
    return "share" if spec["kind"] == "pie" else spec["metric"]


def _gap(spec):
    return gap_min(spec["style"]["ymax"])


def _out_adj(spec):
    adj = {n["id"]: [] for n in spec["nodes"]}
    for a, b in spec["edges"]:
        adj[a].append(b)
    return adj


def _label(spec, nid):
    return next(n["label"] for n in spec["nodes"] if n["id"] == nid)


def _nid(spec, label):
    return next(n["id"] for n in spec["nodes"] if n["label"] == label)


def _bfs(spec, src, dst):
    adj = _out_adj(spec)
    prev, q, seen = {src: None}, deque([src]), {src}
    while q:
        u = q.popleft()
        if u == dst:
            path = []
            while u is not None:
                path.append(u)
                u = prev[u]
            return path[::-1]
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                prev[v] = u
                q.append(v)
    return None


# ------------------------------------------------------------------ base class
class T:
    name = ""
    reasoning = ""
    base = 1
    atype = "number"          # number | integer | category | boolean
    mutate = "values"         # values | edges | types
    families = ("chart",)
    kinds = None              # None = every chart kind

    def applies(self, spec):
        if spec["family"] not in self.families:
            return False
        return self.kinds is None or spec.get("kind") in self.kinds

    def pick(self, spec, rng):
        raise NotImplementedError

    def text(self, spec, p):
        raise NotImplementedError

    def solve(self, spec, p, strict=True):
        raise NotImplementedError

    def evidence(self, spec, p):
        return []

    def highlight(self, spec, p):
        return self.evidence(spec, p)

    def involved(self, spec, p):
        return []

    def options(self, spec, p):
        return None

    def tol(self, spec, p):
        return 0

    def space(self, spec, p):
        if self.atype == "category":
            return {"options": self.options(spec, p)}
        if self.atype == "boolean":
            return {}
        if self.atype == "integer":
            return {"lo": 0, "hi": len(spec["categories"]) if spec["family"] == "chart" else len(spec["nodes"])}
        return {"lo": 0, "hi": spec["style"]["ymax"]}


# ================================================================== chart templates
class Lookup(T):
    name, reasoning, base, atype = "lookup", "perception", 1, "number"

    def pick(self, spec, rng):
        return {"s": rng.choice(spec["series"]), "c": rng.choice(spec["categories"]), "v": rng.randrange(2)}

    def text(self, spec, p):
        s, c = p["s"], p["c"]
        if spec["kind"] == "pie":
            return [f"What percentage of the total does {c} account for?",
                    f"Read the share of {c} from the chart, in percent."][p["v"]]
        return [f"What is the {spec['metric']} ({spec['unit']}) {_prep(spec)} {c}{_of(spec, s)}?",
                f"Read the value of {c}{_of(spec, s)} from the chart, in {spec['unit']}."][p["v"]]

    def solve(self, spec, p, strict=True):
        v = _val(spec, p["s"], p["c"])
        return v, f"{p['s']}[{p['c']}] = {v}"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], p["c"])]

    def involved(self, spec, p):
        return [(p["s"], p["c"])]

    def tol(self, spec, p):
        return base_tol(spec["style"]["ymax"])


class Compare(T):
    name, reasoning, base, atype = "compare", "comparison", 1, "category"

    def pick(self, spec, rng):
        c1, c2 = rng.sample(spec["categories"], 2)
        return {"s": rng.choice(spec["series"]), "c1": c1, "c2": c2, "v": rng.randrange(2)}

    def text(self, spec, p):
        s, a, b = p["s"], p["c1"], p["c2"]
        if spec["kind"] == "pie":
            return [f"Which takes the larger share: {a} or {b}?", f"Is {a} or {b} the bigger slice?"][p["v"]]
        return [f"Which is higher{_of(spec, s)}: {a} or {b}?",
                f"Comparing {a} with {b}{_of(spec, s)}, which has the greater {spec['metric']}?"][p["v"]]

    def solve(self, spec, p, strict=True):
        a, b = _val(spec, p["s"], p["c1"]), _val(spec, p["s"], p["c2"])
        if strict and abs(a - b) < _gap(spec):
            raise Ambiguous("compare margin")
        ans = p["c1"] if a > b else p["c2"]
        return ans, f"{p['c1']}={a}, {p['c2']}={b} -> {ans}"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], p["c1"]), el_id(spec, p["s"], p["c2"])]

    def involved(self, spec, p):
        return [(p["s"], p["c1"]), (p["s"], p["c2"])]

    def options(self, spec, p):
        return [p["c1"], p["c2"]]


class Extremum(T):
    name, reasoning, base, atype = "extremum", "comparison", 2, "category"

    def pick(self, spec, rng):
        return {"s": rng.choice(spec["series"]), "mode": rng.choice(["highest", "lowest"]), "v": rng.randrange(2)}

    def text(self, spec, p):
        s, m = p["s"], p["mode"]
        if spec["kind"] == "pie":
            return [f"Which slice has the {m} share?", f"Which category accounts for the {m} percentage?"][p["v"]]
        sing = spec["entity_singular"]
        return [f"Which {sing} has the {m} {spec['metric']}{_of(spec, s)}?",
                f"Find the {sing} with the {m} value{_of(spec, s)}."][p["v"]]

    def solve(self, spec, p, strict=True):
        rows = sorted(_series_vals(spec, p["s"]), key=lambda r: r[1], reverse=(p["mode"] == "highest"))
        if strict and abs(rows[0][1] - rows[1][1]) < _gap(spec):
            raise Ambiguous("extremum margin")
        return rows[0][0], f"{p['mode']}: {rows[0][0]}={rows[0][1]} (next {rows[1][0]}={rows[1][1]})"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], c) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(p["s"], c) for c in spec["categories"]]

    def options(self, spec, p):
        return list(spec["categories"])


class RankK(T):
    name, reasoning, base, atype = "rank_k", "multi-step", 3, "category"

    def pick(self, spec, rng):
        if len(spec["categories"]) < 4:
            return None
        return {"s": rng.choice(spec["series"]), "k": rng.choice([2, 3]), "v": rng.randrange(2)}

    def text(self, spec, p):
        k = {2: "second", 3: "third"}[p["k"]]
        if spec["kind"] == "pie":
            return [f"Which slice has the {k}-largest share?", f"Rank the slices by share: which one is {k}?"][p["v"]]
        return [f"Which {spec['entity_singular']} has the {k}-highest {spec['metric']}{_of(spec, p['s'])}?",
                f"Ranking by value{_of(spec, p['s'])}, which {spec['entity_singular']} comes {k}?"][p["v"]]

    def solve(self, spec, p, strict=True):
        rows = sorted(_series_vals(spec, p["s"]), key=lambda r: -r[1])
        k = p["k"]
        if strict:
            lo = rows[k - 2][1] - rows[k - 1][1]
            hi = rows[k - 1][1] - rows[k][1]
            if min(lo, hi) < _gap(spec):
                raise Ambiguous("rank margin")
        return rows[k - 1][0], "order: " + " > ".join(f"{c}={v}" for c, v in rows)

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], c) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(p["s"], c) for c in spec["categories"]]

    def options(self, spec, p):
        return list(spec["categories"])


class Difference(T):
    name, reasoning, base, atype = "difference", "arithmetic", 2, "number"

    def pick(self, spec, rng):
        c1, c2 = rng.sample(spec["categories"], 2)
        return {"s": rng.choice(spec["series"]), "c1": c1, "c2": c2, "v": rng.randrange(2)}

    def text(self, spec, p):
        a, b, s = p["c1"], p["c2"], p["s"]
        u = "percentage points" if spec["kind"] == "pie" else spec["unit"]
        return [f"By how many {u} does {a} exceed {b}{_of(spec, s)}?",
                f"What is the difference between {a} and {b}{_of(spec, s)}, in {u}? ({a} minus {b})"][p["v"]]

    def solve(self, spec, p, strict=True):
        a, b = _val(spec, p["s"], p["c1"]), _val(spec, p["s"], p["c2"])
        if strict and a - b < _gap(spec):
            raise Ambiguous("difference margin")
        return a - b, f"{p['c1']}={a} minus {p['c2']}={b} = {a - b}"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], p["c1"]), el_id(spec, p["s"], p["c2"])]

    def involved(self, spec, p):
        return [(p["s"], p["c1"]), (p["s"], p["c2"])]

    def tol(self, spec, p):
        return 2 * base_tol(spec["style"]["ymax"])


class SubsetSum(T):
    name, reasoning, base, atype = "subset_sum", "aggregation", 2, "number"

    def pick(self, spec, rng):
        c1, c2 = rng.sample(spec["categories"], 2)
        return {"s": rng.choice(spec["series"]), "c1": c1, "c2": c2, "v": rng.randrange(2)}

    def text(self, spec, p):
        a, b, s = p["c1"], p["c2"], p["s"]
        if spec["kind"] == "pie":
            return [f"What percentage do {a} and {b} make up together?",
                    f"Add the shares of {a} and {b}. What is the combined percentage?"][p["v"]]
        return [f"What is the combined {spec['metric']} of {a} and {b}{_of(spec, s)}, in {spec['unit']}?",
                f"Add the values of {a} and {b}{_of(spec, s)}. What do you get?"][p["v"]]

    def solve(self, spec, p, strict=True):
        a, b = _val(spec, p["s"], p["c1"]), _val(spec, p["s"], p["c2"])
        return a + b, f"{p['c1']}={a} + {p['c2']}={b} = {a + b}"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], p["c1"]), el_id(spec, p["s"], p["c2"])]

    def involved(self, spec, p):
        return [(p["s"], p["c1"]), (p["s"], p["c2"])]

    def tol(self, spec, p):
        return 2 * base_tol(spec["style"]["ymax"])


class Total(T):
    name, reasoning, base, atype = "total", "aggregation", 2, "number"
    kinds = ("bar", "grouped_bar", "stacked_bar", "line")

    def pick(self, spec, rng):
        return {"s": rng.choice(spec["series"]), "v": rng.randrange(2)}

    def text(self, spec, p):
        plural = spec["entity_plural"]
        return [f"What is the total {spec['metric']}{_of(spec, p['s'])} across all {plural}, in {spec['unit']}?",
                f"Add up every bar or point{_of(spec, p['s'])}. What is the sum in {spec['unit']}?"][p["v"]]

    def solve(self, spec, p, strict=True):
        vs = spec["values"][p["s"]]
        return sum(vs), " + ".join(str(v) for v in vs) + f" = {sum(vs)}"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], c) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(p["s"], c) for c in spec["categories"]]

    def tol(self, spec, p):
        n, tot = len(spec["categories"]), sum(spec["values"][p["s"]])
        b = base_tol(spec["style"]["ymax"])
        return int(min(n * b, max(2 * b, round(0.04 * tot))))


class ThresholdCount(T):
    name, reasoning, base, atype = "threshold_count", "counting", 2, "integer"

    def pick(self, spec, rng):
        s = rng.choice(spec["series"])
        vs = sorted(spec["values"][s], reverse=True)
        k = rng.randrange(1, len(vs))
        lo, hi = vs[k], vs[k - 1]
        if hi - lo < 2 * _gap(spec):
            return None
        t = int(round((hi + lo) / 2 / 5) * 5)
        if not (lo + _gap(spec) <= t <= hi - _gap(spec)):
            t = int(round((hi + lo) / 2))
        return {"s": s, "t": t, "v": rng.randrange(2)}

    def text(self, spec, p):
        t, s = p["t"], p["s"]
        if spec["kind"] == "pie":
            return [f"How many slices are larger than {t}%?", f"Count the slices with a share above {t}%."][p["v"]]
        return [f"How many {spec['entity_plural']} have {spec['metric']} above {t} {spec['unit']}{_of(spec, s)}?",
                f"Count the {spec['entity_plural']}{_of(spec, s)} whose value is greater than {t}."][p["v"]]

    def solve(self, spec, p, strict=True):
        vs = spec["values"][p["s"]]
        if strict and any(abs(v - p["t"]) < _gap(spec) for v in vs):
            raise Ambiguous("threshold margin")
        n = sum(1 for v in vs if v > p["t"])
        return n, f"values {vs}, threshold {p['t']} -> {n} above"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], c) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(p["s"], c) for c in spec["categories"]]


class TrendRise(T):
    name, reasoning, base, atype = "trend_rise", "trend", 3, "category"
    kinds = ("line",)

    def pick(self, spec, rng):
        return {"s": rng.choice(spec["series"]), "v": rng.randrange(2)}

    @staticmethod
    def _pairs(spec):
        cs = spec["categories"]
        return [f"{cs[i]} to {cs[i + 1]}" for i in range(len(cs) - 1)]

    def text(self, spec, p):
        return [f"Between which two consecutive periods did {spec['metric']}{_of(spec, p['s'])} rise the most?",
                f"Which period-to-period step shows the biggest increase{_of(spec, p['s'])}?"][p["v"]]

    def solve(self, spec, p, strict=True):
        vs = spec["values"][p["s"]]
        d = [vs[i + 1] - vs[i] for i in range(len(vs) - 1)]
        order = sorted(range(len(d)), key=lambda i: -d[i])
        if d[order[0]] <= 0:
            raise Ambiguous("no rise")
        if strict and d[order[0]] - d[order[1]] < _gap(spec):
            raise Ambiguous("trend margin")
        return self._pairs(spec)[order[0]], f"changes {d} -> largest rise at {self._pairs(spec)[order[0]]}"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], c) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(p["s"], c) for c in spec["categories"]]

    def options(self, spec, p):
        return self._pairs(spec)


class Monotonic(T):
    name, reasoning, base, atype = "monotonic", "trend", 2, "boolean"
    kinds = ("line",)

    def pick(self, spec, rng):
        return {"s": rng.choice(spec["series"]), "v": rng.randrange(2)}

    def text(self, spec, p):
        return [f"Does {spec['metric']}{_of(spec, p['s'])} increase in every period? Answer yes or no.",
                f"Is each period higher than the one before{_of(spec, p['s'])}? Answer yes or no."][p["v"]]

    def solve(self, spec, p, strict=True):
        vs = spec["values"][p["s"]]
        d = [vs[i + 1] - vs[i] for i in range(len(vs) - 1)]
        if strict and any(abs(x) < max(3, int(0.6 * _gap(spec))) for x in d):
            raise Ambiguous("monotonic margin")
        ans = all(x > 0 for x in d)
        return ans, f"changes {d} -> {'always rising' if ans else 'not always rising'}"

    def evidence(self, spec, p):
        return [el_id(spec, p["s"], c) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(p["s"], c) for c in spec["categories"]]


class CrossCount(T):
    name, reasoning, base, atype = "cross_count", "counting", 3, "integer"
    kinds = ("grouped_bar", "line")

    def pick(self, spec, rng):
        s1, s2 = rng.sample(spec["series"], 2)
        return {"s1": s1, "s2": s2, "v": rng.randrange(2)}

    def text(self, spec, p):
        return [f"In how many {spec['entity_plural']} is {p['s1']} higher than {p['s2']}?",
                f"Count the {spec['entity_plural']} where {p['s1']} beats {p['s2']}."][p["v"]]

    def solve(self, spec, p, strict=True):
        a, b = spec["values"][p["s1"]], spec["values"][p["s2"]]
        if strict and any(abs(x - y) < max(3, int(0.8 * _gap(spec))) for x, y in zip(a, b)):
            raise Ambiguous("cross margin")
        n = sum(1 for x, y in zip(a, b) if x > y)
        return n, f"{p['s1']}={a} vs {p['s2']}={b} -> {n}"

    def evidence(self, spec, p):
        return [el_id(spec, s, c) for s in (p["s1"], p["s2"]) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(s, c) for s in (p["s1"], p["s2"]) for c in spec["categories"]]


class CrossMaxGap(T):
    name, reasoning, base, atype = "cross_max_gap", "multi-step", 3, "category"
    kinds = ("grouped_bar", "line")

    def pick(self, spec, rng):
        s1, s2 = rng.sample(spec["series"], 2)
        return {"s1": s1, "s2": s2, "v": rng.randrange(2)}

    def text(self, spec, p):
        return [f"In which {spec['entity_singular']} is the gap between {p['s1']} and {p['s2']} the largest?",
                f"Where do {p['s1']} and {p['s2']} differ the most?"][p["v"]]

    def solve(self, spec, p, strict=True):
        a, b = spec["values"][p["s1"]], spec["values"][p["s2"]]
        g = [abs(x - y) for x, y in zip(a, b)]
        order = sorted(range(len(g)), key=lambda i: -g[i])
        if strict and g[order[0]] - g[order[1]] < _gap(spec):
            raise Ambiguous("gap margin")
        return spec["categories"][order[0]], f"gaps {g} -> {spec['categories'][order[0]]}"

    def evidence(self, spec, p):
        return [el_id(spec, s, c) for s in (p["s1"], p["s2"]) for c in spec["categories"]]

    def involved(self, spec, p):
        return [(s, c) for s in (p["s1"], p["s2"]) for c in spec["categories"]]

    def options(self, spec, p):
        return list(spec["categories"])


class StackTotal(T):
    name, reasoning, base, atype = "stack_total", "aggregation", 2, "number"
    kinds = ("stacked_bar",)

    def pick(self, spec, rng):
        return {"c": rng.choice(spec["categories"]), "v": rng.randrange(2)}

    def text(self, spec, p):
        return [f"What is the total {spec['metric']} {_prep(spec)} {p['c']} (all series combined), in {spec['unit']}?",
                f"How tall is the whole stacked bar for {p['c']}, in {spec['unit']}?"][p["v"]]

    def solve(self, spec, p, strict=True):
        vs = [_val(spec, s, p["c"]) for s in spec["series"]]
        return sum(vs), " + ".join(map(str, vs)) + f" = {sum(vs)}"

    def evidence(self, spec, p):
        return [el_id(spec, s, p["c"]) for s in spec["series"]]

    def involved(self, spec, p):
        return [(s, p["c"]) for s in spec["series"]]

    def tol(self, spec, p):
        return 2 * base_tol(spec["style"]["ymax"])


class Share(T):
    name, reasoning, base, atype = "share", "arithmetic", 3, "number"
    kinds = ("stacked_bar",)

    def pick(self, spec, rng):
        return {"c": rng.choice(spec["categories"]), "s": rng.choice(spec["series"]), "v": rng.randrange(2)}

    def text(self, spec, p):
        return [f"What percentage of the {p['c']} total comes from {p['s']}?",
                f"{p['s']} is what share (in percent) of the whole {p['c']} bar?"][p["v"]]

    def solve(self, spec, p, strict=True):
        vs = {s: _val(spec, s, p["c"]) for s in spec["series"]}
        tot = sum(vs.values())
        ans = int(round(100 * vs[p["s"]] / tot))
        return ans, f"{p['s']}={vs[p['s']]} of total {tot} = {ans}%"

    def evidence(self, spec, p):
        return [el_id(spec, s, p["c"]) for s in spec["series"]]

    def involved(self, spec, p):
        return [(s, p["c"]) for s in spec["series"]]

    def tol(self, spec, p):
        return 4


# ================================================================== flow templates
class FlowT(T):
    families = ("flow",)
    mutate = "edges"

    def space(self, spec, p):
        if self.atype == "category":
            return {"options": self.options(spec, p)}
        if self.atype == "integer":
            return {"lo": 0, "hi": 6}
        return {}


class CountType(FlowT):
    name, reasoning, base, atype = "count_type", "counting", 1, "integer"
    mutate = "types"

    def pick(self, spec, rng):
        return {"t": rng.choice(["process", "decision", "end"]), "v": rng.randrange(2)}

    def text(self, spec, p):
        word = {"process": "step", "decision": "decision", "end": "end"}[p["t"]]
        return [f"How many {word} boxes does the diagram contain? (see the colour legend)",
                f"Count the boxes of the {word} type, using the legend colours."][p["v"]]

    def solve(self, spec, p, strict=True):
        n = sum(1 for nd in spec["nodes"] if nd["type"] == p["t"])
        if n == 0:
            raise Ambiguous("zero count")
        return n, f"{n} nodes of type {p['t']}"

    def evidence(self, spec, p):
        return [f"node:{nd['id']}" for nd in spec["nodes"] if nd["type"] == p["t"]]

    def involved(self, spec, p):
        return [nd["id"] for nd in spec["nodes"]]


class OutDegree(FlowT):
    name, reasoning, base, atype = "out_degree", "counting", 2, "integer"

    def pick(self, spec, rng):
        cands = [n for n in spec["nodes"] if n["type"] != "end"]
        return {"n": rng.choice(cands)["id"], "v": rng.randrange(2)}

    def text(self, spec, p):
        lab = _label(spec, p["n"])
        return [f"How many arrows leave the box labelled '{lab}'?",
                f"Count the outgoing arrows of '{lab}'."][p["v"]]

    def solve(self, spec, p, strict=True):
        outs = _out_adj(spec)[p["n"]]
        return len(outs), f"{p['n']} -> {outs}"

    def evidence(self, spec, p):
        return [f"node:{p['n']}"] + [f"edge:{p['n']}>{d}" for d in _out_adj(spec)[p["n"]]]

    def involved(self, spec, p):
        return [p["n"]]


class Successor(FlowT):
    name, reasoning, base, atype = "successor", "perception", 2, "category"

    def pick(self, spec, rng):
        adj = _out_adj(spec)
        cands = [n for n, o in adj.items() if len(o) == 1]
        if not cands:
            return None
        return {"n": rng.choice(cands), "v": rng.randrange(2)}

    def text(self, spec, p):
        lab = _label(spec, p["n"])
        return [f"Which box does the single arrow from '{lab}' point to?",
                f"Follow the arrow leaving '{lab}'. Which box does it reach?"][p["v"]]

    def solve(self, spec, p, strict=True):
        outs = _out_adj(spec)[p["n"]]
        if len(outs) != 1:
            raise Ambiguous("not unique")
        return _label(spec, outs[0]), f"{p['n']} -> {outs[0]}"

    def evidence(self, spec, p):
        outs = _out_adj(spec)[p["n"]]
        return [f"node:{p['n']}"] + [f"edge:{p['n']}>{d}" for d in outs] + [f"node:{d}" for d in outs]

    def involved(self, spec, p):
        return [p["n"]]

    def options(self, spec, p):
        return [n["label"] for n in spec["nodes"] if n["id"] != p["n"]]


class Reachable(FlowT):
    name, reasoning, base, atype = "reachable", "multi-step", 3, "boolean"

    def pick(self, spec, rng):
        a, b = rng.sample(spec["nodes"], 2)
        if a["layer"] >= b["layer"]:
            a, b = b, a
        if a["layer"] == b["layer"]:
            return None
        return {"a": a["id"], "b": b["id"], "v": rng.randrange(2)}

    def text(self, spec, p):
        la, lb = _label(spec, p["a"]), _label(spec, p["b"])
        return [f"Starting at '{la}', can you reach '{lb}' by following the arrows? Answer yes or no.",
                f"Is there a route of arrows from '{la}' to '{lb}'? Answer yes or no."][p["v"]]

    def solve(self, spec, p, strict=True):
        path = _bfs(spec, p["a"], p["b"])
        return (path is not None), (" -> ".join(path) if path else f"no path {p['a']} to {p['b']}")

    def evidence(self, spec, p):
        return [f"edge:{a}>{b}" for a, b in spec["edges"]] + [f"node:{p['a']}", f"node:{p['b']}"]

    def highlight(self, spec, p):
        path = _bfs(spec, p["a"], p["b"])
        if not path:
            return [f"node:{p['a']}", f"node:{p['b']}"]
        return [f"node:{x}" for x in path] + [f"edge:{path[i]}>{path[i + 1]}" for i in range(len(path) - 1)]

    def involved(self, spec, p):
        return [p["a"], p["b"]]


class PathCount(FlowT):
    name, reasoning, base, atype = "path_count", "multi-step", 3, "integer"

    @staticmethod
    def _paths(spec, a, b):
        adj, out = _out_adj(spec), []

        def dfs(u, trail):
            if u == b:
                out.append(trail)
                return
            for v in adj[u]:
                dfs(v, trail + [v])
        dfs(a, [a])
        return out

    def pick(self, spec, rng):
        pairs = [(a["id"], b["id"]) for a in spec["nodes"] for b in spec["nodes"]
                 if b["layer"] - a["layer"] >= 2 and self._paths(spec, a["id"], b["id"])]
        if not pairs:
            return None
        a, b = rng.choice(pairs)
        return {"a": a, "b": b, "v": rng.randrange(2)}

    def text(self, spec, p):
        la, lb = _label(spec, p["a"]), _label(spec, p["b"])
        return [f"How many different routes of arrows lead from '{la}' to '{lb}'?",
                f"Count the distinct paths that start at '{la}' and end at '{lb}'."][p["v"]]

    def solve(self, spec, p, strict=True):
        paths = self._paths(spec, p["a"], p["b"])
        if not paths or len(paths) > 6:
            raise Ambiguous("path count out of range")
        return len(paths), "; ".join("->".join(x) for x in paths)

    def evidence(self, spec, p):
        return [f"edge:{a}>{b}" for a, b in spec["edges"]] + [f"node:{p['a']}", f"node:{p['b']}"]

    def highlight(self, spec, p):
        nodes, edges = set(), set()
        for path in self._paths(spec, p["a"], p["b"]):
            nodes.update(path)
            edges.update(f"edge:{path[i]}>{path[i + 1]}" for i in range(len(path) - 1))
        return [f"node:{x}" for x in nodes] + sorted(edges)

    def involved(self, spec, p):
        return [p["a"], p["b"]]


class MostOut(FlowT):
    name, reasoning, base, atype = "most_out", "comparison", 2, "category"

    def pick(self, spec, rng):
        return {"v": rng.randrange(2)}

    def text(self, spec, p):
        return ["Which box has the most outgoing arrows?", "Which box is the busiest hub (most arrows leaving it)?"][p["v"]]

    def solve(self, spec, p, strict=True):
        adj = _out_adj(spec)
        order = sorted(adj, key=lambda n: -len(adj[n]))
        if len(adj[order[0]]) == len(adj[order[1]]):
            raise Ambiguous("tie")
        return _label(spec, order[0]), f"out-degrees {{{', '.join(f'{k}:{len(v)}' for k, v in adj.items())}}}"

    def evidence(self, spec, p):
        return [f"edge:{a}>{b}" for a, b in spec["edges"]] + [f"node:{n['id']}" for n in spec["nodes"]]

    def involved(self, spec, p):
        return [n["id"] for n in spec["nodes"]]

    def options(self, spec, p):
        return [n["label"] for n in spec["nodes"]]


TEMPLATES = {t.name: t for t in (
    Lookup(), Compare(), Extremum(), RankK(), Difference(), SubsetSum(), Total(), ThresholdCount(),
    TrendRise(), Monotonic(), CrossCount(), CrossMaxGap(), StackTotal(), Share(),
    CountType(), OutDegree(), Successor(), Reachable(), PathCount(), MostOut(),
)}

CHART_KINDS = ("bar", "grouped_bar", "stacked_bar", "line", "pie")


def plan_items():
    """Every (family, kind, template) combination the factory can produce."""
    items = []
    for kind in CHART_KINDS:
        probe = {"family": "chart", "kind": kind}
        for t in TEMPLATES.values():
            if t.applies(probe):
                items.append(("chart", kind, t.name))
    for t in TEMPLATES.values():
        if "flow" in t.families:
            items.append(("flow", "flow", t.name))
    return items
