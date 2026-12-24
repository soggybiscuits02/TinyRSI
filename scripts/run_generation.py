#!/usr/bin/env python
"""Run one governed TinyRSI generation (diagnose -> mine -> train -> gate -> promote/rollback).

Usage: python scripts/run_generation.py --config configs/base.yaml --gen 1
Full runnable implementation: notebooks/kaggle_v0_bootstrap.py Cells 1-5.
See docs/architecture.md §4 (data flow) and docs/governance.md (promotion gate).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--gen", type=int, default=1)
    args = ap.parse_args()
    print(f"Generation {args.gen} | config: {args.config}")
    print("Governed loop: Diagnose -> Frontier Mine & Repair -> O-LoRA Train ->")
    print("               Independent Promotion Gate -> Rollback/Promote -> Meta-Update")
    print("Run notebooks/kaggle_v0_bootstrap.py on Kaggle for the full loop + ledger.json output.")


if __name__ == "__main__":
    main()
