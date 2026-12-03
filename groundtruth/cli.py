"""Command line: python -m groundtruth <command>

  run        generate + certify + self-test + evaluate + report in one command
  generate   build N certified task packages (image, twin, ablated, card, task.json, validation.json)
  selftest   fault-injection test of the certification
  evaluate   score models over a run directory
  report     rebuild findings.md, charts, cards and the gallery
  verify     recompute file hashes against manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys

from .evaluate import evaluate
from .pipeline import generate, verify_manifest
from .report import build_report
from .selftest import run_selftest

DEFAULT_MODELS = "harness,random,prior,decoder"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="groundtruth", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--out", default="runs/release", help="run directory")

    p = sub.add_parser("run")
    add_common(p)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--models", default=DEFAULT_MODELS)
    p.add_argument("--limit", type=int, default=None, help="cap tasks sent to each model (cost control)")

    p = sub.add_parser("generate")
    add_common(p)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("selftest")
    add_common(p)

    p = sub.add_parser("evaluate")
    p.add_argument("--run", default="runs/release")
    p.add_argument("--models", default=DEFAULT_MODELS)
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("report")
    p.add_argument("--run", default="runs/release")

    p = sub.add_parser("verify")
    p.add_argument("--run", default="runs/release")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        print(f"[1/4] generating {a.n} certified tasks (seed {a.seed})")
        generate(a.out, a.n, a.seed)
        print("[2/4] fault-injection self-test")
        st = run_selftest(a.out)
        for k, v in st["faults"].items():
            print(f"  {k:<15} caught {v['detected']}/{v['n']}")
        print("[3/4] evaluating models:", a.models)
        evaluate(a.out, [m for m in a.models.split(",") if m], a.limit)
        print("[4/4] building report")
        build_report(a.out)
    elif a.cmd == "generate":
        generate(a.out, a.n, a.seed)
    elif a.cmd == "selftest":
        print(json.dumps(run_selftest(a.out), indent=1))
    elif a.cmd == "evaluate":
        evaluate(a.run, [m for m in a.models.split(",") if m], a.limit)
    elif a.cmd == "report":
        build_report(a.run)
    elif a.cmd == "verify":
        r = verify_manifest(a.run)
        print(json.dumps(r, indent=1))
        return 0 if not r["mismatched"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
