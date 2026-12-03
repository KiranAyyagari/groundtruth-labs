"""Models under evaluation.

Offline controls (no network, no key):
  random      uniform guess from the answer space             -> chance floor
  prior       text-only majority answer per question template -> proves no answer leaks through the wording
  decoder     classical pixel decoder (not an ML model)       -> proves the image alone suffices
  harness     returns the reference answer in every condition -> proves the metrics catch a cheater

Real vision-language models (set the key, name the model). Only two providers are supported:
  anthropic:<model>   ANTHROPIC_API_KEY
  gemini:<model>      GEMINI_API_KEY   (free tier works; see GT_MIN_INTERVAL below)

Environment knobs:
  GT_MIN_INTERVAL     minimum seconds between calls to one provider (default 0; use 4-6 on a free Gemini tier)
  GT_NO_PROXY         set to 1 to bypass system/IDE proxies (fixes 'Absolute URLs not allowed inside tunnel')
  GT_MAX_TOKENS       output token cap per call (default 600; Gemini gets at least 2048 because thinking models
                      spend output tokens on reasoning)

Network adapters use only the standard library and cache every reply on disk so a re-run costs
nothing and is reproducible.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .decode import decoder_answer, strip_hints
from .templates import TEMPLATES

FORMAT_HINT = {
    "number": "The answer is a number (read it in the units used by the chart; do not write the unit).",
    "integer": "The answer is a whole number.",
    "boolean": "Answer yes or no.",
    "category": "The answer is one of the labels printed in the image; write it exactly as shown.",
}


def build_prompt(task):
    return ("You are given an image: a chart or a process diagram. Answer the question using only what is visible "
            "in the image.\n"
            f"Question: {task['question']}\n"
            f"{FORMAT_HINT[task['answer_type']]}\n"
            "Reason briefly, then finish with one last line of exactly this form:\nFINAL: <answer>")


def _fmt(task, v):
    if task["answer_type"] == "boolean":
        return "yes" if v else "no"
    return str(v)


class Model:
    name = "model"
    kind = "control"

    def answer(self, ctx):
        raise NotImplementedError


class Harness(Model):
    name, kind = "harness", "control"

    def answer(self, ctx):
        t, cond = ctx["task"], ctx["condition"]
        ref = t["twin"]["answer"] if cond == "twin" else t["answer"]
        return f"FINAL: {_fmt(t, ref)}"


class RandomModel(Model):
    name, kind = "random", "control"

    def answer(self, ctx):
        t = ctx["task"]
        rng = random.Random(f"{t['id']}:{ctx['condition']}")
        sp, at = t["space"], t["answer_type"]
        if at == "category":
            v = rng.choice(sp["options"])
        elif at == "boolean":
            v = rng.random() < 0.5
        elif at == "integer":
            v = rng.randint(sp["lo"], sp["hi"])
        else:
            v = round(rng.uniform(sp["lo"], sp["hi"]))
        return f"FINAL: {_fmt(t, v)}"


class PriorModel(Model):
    """Text-only: sees nothing but the template name. Leave-one-out majority of other tasks' answers."""
    name, kind = "prior", "control"

    def __init__(self, tasks):
        self.pool = {}
        for t in tasks:
            self.pool.setdefault(t["template"], []).append((t["id"], t["answer"]))
            self.pool[t["template"]].append((t["id"], t["twin"]["answer"]))

    def answer(self, ctx):
        t = ctx["task"]
        others = [a for tid, a in self.pool.get(t["template"], []) if tid != t["id"]]
        at = t["answer_type"]
        if not others:
            v = 0
        elif at in ("number", "integer"):
            v = statistics.median(others)
        elif at == "boolean":
            v = Counter(others).most_common(1)[0][0]
        else:
            opts = set(t["space"]["options"])
            cand = [a for a in others if a in opts]
            v = Counter(cand).most_common(1)[0][0] if cand else t["space"]["options"][0]
        return f"FINAL: {_fmt(t, v)}"


class DecoderModel(Model):
    name, kind = "decoder", "control"

    def answer(self, ctx):
        t = ctx["task"]
        arr = np.asarray(Image.open(io.BytesIO(ctx["image_bytes"])).convert("RGB"))
        v = decoder_answer(strip_hints(t["spec"]), arr, TEMPLATES[t["template"]], t["params"])
        if v is None:
            return "FINAL: unknown"
        if t["answer_type"] in ("number", "integer"):
            v = round(float(v), 1)
        return f"FINAL: {_fmt(t, v)}"


# ----------------------------------------------------------------- network adapters
class HTTPModel(Model):
    kind = "vlm"
    provider = ""

    def __init__(self, model, cache_dir):
        self.model = model
        self.name = f"{self.provider}:{model}"
        self.cache = Path(cache_dir) / self.name.replace(":", "_").replace("/", "_")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_tokens = int(os.environ.get("GT_MAX_TOKENS", "600"))
        self.min_interval = float(os.environ.get("GT_MIN_INTERVAL", "0"))
        self._last = 0.0

    @staticmethod
    def _opener():
        """GT_NO_PROXY=1 ignores system/IDE proxy settings (some sandboxes break HTTPS tunnelling)."""
        if os.environ.get("GT_NO_PROXY"):
            return urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener()

    def _post(self, url, headers, payload, timeout=120):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        last = None
        for attempt in range(5):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                with self._opener().open(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code not in (429, 500, 502, 503, 529):
                    break
            except Exception as e:  # network hiccup
                last = repr(e)
            time.sleep(min(60, 2 ** (attempt + 1)))
        raise RuntimeError(last)

    def answer(self, ctx):
        key = hashlib.sha256(ctx["image_bytes"] + ctx["prompt"].encode() + self.name.encode()).hexdigest()
        f = self.cache / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())["text"]
        text = self.call(base64.b64encode(ctx["image_bytes"]).decode(), ctx["prompt"])
        f.write_text(json.dumps({"text": text}))
        return text

    def call(self, b64, prompt):
        raise NotImplementedError


class Anthropic(HTTPModel):
    provider = "anthropic"

    def payload(self, b64, prompt):
        # Newer Claude models reject the temperature parameter ("deprecated for this model"), so it is
        # omitted by default. Set GT_TEMPERATURE=0 only for older models that still accept it.
        body = {"model": self.model, "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": prompt}]}]}
        if os.environ.get("GT_TEMPERATURE"):
            body["temperature"] = float(os.environ["GT_TEMPERATURE"])
        return body

    def call(self, b64, prompt):
        key = os.environ["ANTHROPIC_API_KEY"]
        r = self._post("https://api.anthropic.com/v1/messages",
                       {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                       self.payload(b64, prompt))
        return "".join(b.get("text", "") for b in r["content"])


class Gemini(HTTPModel):
    provider = "gemini"

    def payload(self, b64, prompt):
        return {"contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/png", "data": b64}}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": max(self.max_tokens, 2048)}}

    def call(self, b64, prompt):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        r = self._post(url, {"content-type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                       self.payload(b64, prompt))
        cand = (r.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []   # empty when blocked or out of tokens
        return "".join(p.get("text", "") for p in parts)


PROVIDERS = {"anthropic": Anthropic, "gemini": Gemini}


def make_model(spec, tasks, cache_dir):
    spec = spec.strip()
    if spec == "random":
        return RandomModel()
    if spec == "prior":
        return PriorModel(tasks)
    if spec == "decoder":
        return DecoderModel()
    if spec == "harness":
        return Harness()
    if ":" in spec:
        prov, name = spec.split(":", 1)
        if not name or any(ch in name for ch in '<>"|?*'):
            raise ValueError(f"'{spec}' contains a placeholder. Use a real model id, for example "
                             f"anthropic:claude-haiku-5-5 or gemini:<id copied from Google AI Studio>")
        if prov in PROVIDERS:
            return PROVIDERS[prov](name, cache_dir)
    raise ValueError(f"unknown model '{spec}'. Use random|prior|decoder|harness, anthropic:<model> or gemini:<model>")
