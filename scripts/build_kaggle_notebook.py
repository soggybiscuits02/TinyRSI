#!/usr/bin/env python
"""Build a valid Kaggle/Jupyter .ipynb from the canonical # %% cell source.

Usage: python scripts/build_kaggle_notebook.py [SRC] [OUT]
Defaults: notebooks/kaggle_v0_bootstrap.py -> notebooks/kaggle_v0_bootstrap.ipynb
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "notebooks" / "kaggle_v0_bootstrap.py"
DEFAULT_OUT = ROOT / "notebooks" / "kaggle_v0_bootstrap.ipynb"


def source_to_notebook(text: str) -> dict:
    lines = text.splitlines(keepends=True)
    cells: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if re.match(r"^# %%", line):
            if current:
                cells.append(current)
            current = []
            continue
        current.append(line)
    if current:
        cells.append(current)

    nb_cells = []
    for cell_lines in cells:
        source = "".join(cell_lines).rstrip("\n")
        if not source.strip():
            continue
        if not source.endswith("\n"):
            source += "\n"
        nb_cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            }
        )
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    nb = source_to_notebook(src.read_text(encoding="utf-8"))
    if not nb["cells"]:
        raise SystemExit(f"no cells found in {src}")
    out.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
