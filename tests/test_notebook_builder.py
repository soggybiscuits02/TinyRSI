"""Tests for the canonical Kaggle notebook source and its .ipynb build."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "kaggle_v0_bootstrap.py"
IPYNB = ROOT / "notebooks" / "kaggle_v0_bootstrap.ipynb"
BUILDER = ROOT / "scripts" / "build_kaggle_notebook.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_kaggle_notebook", BUILDER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_source_compiles_and_has_pinned_defaults():
    source = SRC.read_text(encoding="utf-8")
    compile(source, str(SRC), "exec")
    assert "RUN_GENERATIONS = 3" in source
    assert 'BASE_MODEL_ID = "Qwen/Qwen3-4B"' in source
    assert 'QUANT_TYPE = "nf4"' in source
    assert 'ATTENTION = "sdpa"' in source
    assert "DOUBLE_QUANT = True" in source


def test_generated_notebook_is_valid_and_matches_builder():
    nb = json.loads(IPYNB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 8
    for i, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] == "code"
        assert cell["outputs"] == []
        compile("".join(cell["source"]), f"cell-{i}", "exec")

    builder = _load_builder()
    expected = builder.source_to_notebook(SRC.read_text(encoding="utf-8"))
    assert json.loads(IPYNB.read_text(encoding="utf-8")) == expected


def test_notebook_contains_full_e0_to_e3_stack():
    nb = json.loads(IPYNB.read_text(encoding="utf-8"))
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    for needle in (
        "build_evalplus_splits",
        "manifest_sha256",
        "_check_disjoint",
        "verify_evalplus",
        "_oracle_selftest",
        "BitsAndBytesConfig",
        "float16",
        "canonical_solution",
        "entry_point",
        "mine_asymmetric_frontier",
        "ENABLE_THINKING_MINING",
        "_cosine_lr_schedule",
        "cand_select_tasks",
        "best_cand_select_pass1",
        "paired_bootstrap_delta",
        "train_orthogonal_lora",
        "activation_checkpointing_kwargs",
        "enable_input_require_grads",
        "MetaControllerUCB",
        "sealed_final",
    ):
        assert needle in text, f"missing {needle}"


def test_builder_keeps_cells_separate(tmp_path):
    builder = _load_builder()
    nb = builder.source_to_notebook("# %% Cell 1\nx = 1\n# %% Cell 2\ny = 2\n")
    assert len(nb["cells"]) == 2
    assert "".join(nb["cells"][0]["source"]).strip() == "x = 1"
    assert "".join(nb["cells"][1]["source"]).strip() == "y = 2"
