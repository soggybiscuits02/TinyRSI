"""O-LoRA orthogonality unit tests (CPU tensors, no GPU/peft required)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from tinyrsi.training.sft_dpo.olora import orthogonal_penalty


def _fake_model(lora_a_tensors: dict[str, torch.Tensor]):
    """Fake peft model exposing named_parameters() with lora_A entries."""

    def named_parameters():
        for name, t in lora_a_tensors.items():
            yield name, torch.nn.Parameter(t.clone())

    return SimpleNamespace(named_parameters=named_parameters)


def test_orthogonality_penalty_zero_for_row_orthogonal_adapters():
    # Row-space orthogonality: A_prev @ A_current^T == 0 means input subspaces
    # do not overlap -> zero penalty.
    prior_A = {"q_proj.lora_A": [torch.tensor([[1.0, 0.0]])]}
    current = _fake_model({"q_proj.lora_A": torch.tensor([[0.0, 1.0]])})
    orth = orthogonal_penalty(current, prior_A, device="cpu")
    assert orth.item() == 0.0


def test_orthogonality_penalty_positive_for_overlapping_adapters():
    prior_A = {"q_proj.lora_A": [torch.tensor([[1.0, 0.0]])]}
    current = _fake_model({"q_proj.lora_A": torch.tensor([[1.0, 0.0]])})
    orth = orthogonal_penalty(current, prior_A, device="cpu")
    assert orth.item() == 1.0


def test_orthogonality_penalty_empty_prior_is_zero():
    current = _fake_model({"q_proj.lora_A": torch.tensor([[1.0, 0.0]])})
    orth = orthogonal_penalty(current, {}, device="cpu")
    assert orth.item() == 0.0


def test_orthogonality_penalty_skips_non_lora_A_params():
    prior_A = {"q_proj.lora_A": [torch.tensor([[1.0, 0.0]])]}
    current = _fake_model({"q_proj.lora_B": torch.tensor([[1.0, 0.0]])})
    orth = orthogonal_penalty(current, prior_A, device="cpu")
    assert orth.item() == 0.0
