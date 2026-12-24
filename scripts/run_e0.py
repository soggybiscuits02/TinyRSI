#!/usr/bin/env python
"""E0 — Frozen baseline: anchor + promo_gate pass@1 with no training.

Usage: python scripts/run_e0.py --config configs/base.yaml
See docs/experiments.md (E0) and docs/benchmarks.md.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import yaml  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print("Config:", cfg["base_model"], "| state_root:", cfg["state_root"])
    print("E0 is implemented in notebooks/kaggle_v0_bootstrap.py Cell 5 (eval_split).")
    print("Run that notebook on Kaggle (GPU T4x2/P100, Internet On) to produce E0 numbers.")
    print("Expected output: anchor pass@1 + promo_gate pass@1 for the frozen base model.")


if __name__ == "__main__":
    main()
