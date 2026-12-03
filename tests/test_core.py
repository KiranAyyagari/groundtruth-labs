import json
import random

import numpy as np
import pytest

from groundtruth.decode import decoder_answer, strip_hints
from groundtruth.models import PROVIDERS, Anthropic, Gemini, build_prompt, make_model
from groundtruth.pipeline import generate, verify_manifest
from groundtruth.render import render
from groundtruth.sampler import build_task
from groundtruth.scoring import is_correct, parse, wilson
from groundtruth.selftest import run_selftest
from groundtruth.templates import TEMPLATES, plan_items
from groundtruth.validate import answers_match, validate_task

ITEMS = plan_items()


@pytest.mark.parametrize("item", ITEMS, ids=[f"{k}-{t}" for _, k, t in ITEMS])
def test_pixel_decoder_reproduces_reference_answer(item):
    """For every (family, kind, template) the model-free decoder must recover the spec answer."""
    fam, kind, tname = item
    tmpl = TEMPLATES[tname]
    ok = 0
    for rep in range(3):
        t = build_task(random.Random(f"t:{tname}:{kind}:{rep}"), fam, kind, tname, labeled=bool(rep % 2))
        assert t is not None, "factory could not build this combination"
        arr = np.asarray(render(t["spec"])[0])
        got = decoder_answer(strip_hints(t["spec"]), arr, tmpl, t["params"])
        ok += answers_match(tmpl, t["spec"], t["params"], t["answer"], got)
    assert ok == 3


def test_twin_answer_differs_and_follows_data():
    t = build_task(random.Random(11), "chart", "grouped_bar", "extremum", True)
    tmpl = TEMPLATES["extremum"]
    assert t["answer"] != t["twin_answer"]
    arr = np.asarray(render(t["twin_spec"])[0])
    assert decoder_answer(strip_hints(t["twin_spec"]), arr, tmpl, t["params"]) == t["twin_answer"]


def test_ablation_removes_the_answer():
    t = build_task(random.Random(5), "chart", "bar", "rank_k", False)
    tmpl = TEMPLATES["rank_k"]
    ev = tmpl.evidence(t["spec"], t["params"])
    arr = np.asarray(render(t["spec"], mask_ids=ev)[0])
    assert decoder_answer(strip_hints(t["spec"]), arr, tmpl, t["params"]) is None


def test_generation_is_deterministic():
    a = build_task(random.Random("x"), "chart", "line", "trend_rise", True)
    b = build_task(random.Random("x"), "chart", "line", "trend_rise", True)
    assert a["spec"] == b["spec"] and a["answer"] == b["answer"] and a["twin_spec"] == b["twin_spec"]


def test_certification_rejects_wrong_reference_answer():
    t = build_task(random.Random(3), "chart", "stacked_bar", "stack_total", True)
    t["answer"] = t["answer"] + 40          # corrupt the reference
    result, _ = validate_task(t, set())
    assert not result["passed"]
    assert any(c["name"] == "pixel_decode" and not c["passed"] for c in result["checks"])


def test_scoring_parsers():
    assert parse("number", "so about $1,284.5\nFINAL: 1,284.5") == 1284.5
    assert parse("boolean", "FINAL: Yes, it does") is True
    assert parse("boolean", "FINAL: not sure") is None
    assert parse("category", "FINAL: **Cedar**", ["Alder", "Cedar"]) == "Cedar"
    assert parse("category", "I think the Birch region", ["Alder", "Birch"]) == "Birch"
    assert is_correct("number", 101.0, 100, tol=2) and not is_correct("number", 104.0, 100, tol=2)
    assert is_correct("integer", 3.0, 3) and not is_correct("integer", None, 3)
    lo, hi = wilson(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0


def test_adapters_build_valid_payloads_without_network(tmp_path):
    task = {"question": "Which is higher: A or B?", "answer_type": "category"}
    prompt = build_prompt(task)
    assert "FINAL:" in prompt
    a = Anthropic("m", tmp_path).payload("AAAA", prompt)
    assert a["messages"][0]["content"][0]["source"]["media_type"] == "image/png"
    assert "temperature" not in a            # newer Claude models reject it
    assert Gemini("m", tmp_path).payload("AAAA", prompt)["contents"][0]["parts"][1]["inline_data"]["data"] == "AAAA"


def test_end_to_end_small_run(tmp_path):
    out = tmp_path / "run"
    summary = generate(out, n=10, seed=3, log=lambda *_: None)
    assert summary["certified"] == 10
    st = run_selftest(out)
    for name, f in st["faults"].items():
        assert f["detected"] == f["n"], (name, st["undetected"])
    assert verify_manifest(out)["mismatched"] == []
    rows = [json.loads(line) for line in (out / "tasks.jsonl").read_text().splitlines()]
    assert len(rows) == 10 and all("answer" in r for r in rows)


def test_only_anthropic_and_gemini_are_supported(tmp_path):
    assert set(PROVIDERS) == {"anthropic", "gemini"}
    with pytest.raises(ValueError):
        make_model("openai:gpt", [], tmp_path)
    with pytest.raises(ValueError):
        make_model("ollama:llava", [], tmp_path)


def test_gemini_reply_without_text_parts_is_an_empty_string_not_a_crash(tmp_path, monkeypatch):
    g = Gemini("m", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(g, "_post", lambda *a, **k: {"candidates": [{"finishReason": "MAX_TOKENS", "content": {}}]})
    assert g.call("AAAA", "p") == ""
    monkeypatch.setattr(g, "_post", lambda *a, **k: {"promptFeedback": {"blockReason": "SAFETY"}})
    assert g.call("AAAA", "p") == ""
