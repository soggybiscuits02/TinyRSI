"""O-LoRA: orthogonal skill-subspace training (Breakthrough 2).

Frozen 4B base as immutable kernel; new skills factorize into low-rank adapters
penalized toward orthogonality with prior skill subspaces:
    L_total = L_task + lam_orth * sum_i ||A_i A_k^T||_F^2
(i.e. row-space / input-subspace orthogonality; O(r^2) Gram matrices).
See docs/mathematics.md §6 and docs/proofs.md P2.
"""

from __future__ import annotations

import gc
import os
import random
import time
from typing import Any, Dict, List

import torch


def collect_prior_lora_A(archive_dirs: List[str]) -> Dict[str, List[torch.Tensor]]:
    """Load A matrices of prior promoted skill adapters for orthogonal regularization."""
    from safetensors.torch import load_file

    prior_A: Dict[str, List[torch.Tensor]] = {}
    for d in archive_dirs:
        w_path = os.path.join(d, "adapter_model.safetensors")
        if os.path.exists(w_path):
            sd = load_file(w_path, device="cuda:0")
            for k, v in sd.items():
                if "lora_A" in k:
                    prior_A.setdefault(k, []).append(v.detach().float())
    return prior_A


def orthogonal_penalty(
    peft_model: torch.nn.Module,
    prior_A: Dict[str, List[torch.Tensor]],
    device: str = "cuda:0",
) -> torch.Tensor:
    """Row-space (input-subspace) orthogonality: sum ||A_prior @ A_current^T||_F^2.

    A matrices are r x d (r rank, d input dim). Rows of A span the input
    subspace a skill writes to; making row spaces orthogonal (A A^T ~= 0,
    an r x r Gram matrix) prevents one skill from overwriting another's
    input directions. This is the O(r^2) form matching docs/mathematics.md §6
    (stated there as the equivalent input-subspace orthogonality condition).
    """
    orth = torch.tensor(0.0, device=device)
    if not prior_A:
        return orth
    for name, param in peft_model.named_parameters():
        if "lora_A" not in name:
            continue
        for pk, plist in prior_A.items():
            if pk.split("lora_A")[0].split(".")[-2] in name:
                for A_prev in plist:
                    if A_prev.shape[1] == param.shape[1]:
                        prod = torch.matmul(A_prev, param.float().t())
                        orth = orth + torch.sum(prod**2)
    return orth


def train_orthogonal_lora(
    base_model: torch.nn.Module,
    tokenizer: Any,
    train_examples: List[Dict[str, Any]],
    archive_dirs: List[str],
    out_dir: str,
    epochs: int = 2,
    lr: float = 1.5e-4,
    lam_orth: float = 0.05,
    grad_accum: int = 4,
    max_seq_len: int = 1536,
) -> float:
    """Train one orthogonal skill adapter. Returns GPU-minutes consumed.

    NOTE (v0 skeleton): the full Kaggle implementation (tokenization with
    completion-only loss masking, grad accumulation, checkpointing) is in
    notebooks/kaggle_v0_bootstrap.py Cell 4. This function wires the same
    components for importable use; verify on Kaggle before scaling.
    """
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    t0 = time.time()
    base_model.config.use_cache = False
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    prior_A = collect_prior_lora_A(archive_dirs)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)

    encoded = []
    for ex in train_examples:
        p_msgs = [{"role": "user", "content": ex["prompt"]}]
        try:
            p_txt = tokenizer.apply_chat_template(
                p_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p_txt = tokenizer.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
        full_txt = p_txt + ex["completion"] + tokenizer.eos_token
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_txt, truncation=True, max_length=max_seq_len, add_special_tokens=False)["input_ids"]
        # Mask the prompt portion; supervise only completion tokens. If truncation
        # removes every completion token (len(f_ids) <= len(p_ids)), there is nothing
        # to supervise -- skip the example rather than zeroing its entire loss.
        if len(f_ids) <= len(p_ids):
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        encoded.append((torch.tensor(f_ids), torch.tensor(labels), ex.get("weight", 1.0)))

    peft_model.train()
    for ep in range(epochs):
        random.shuffle(encoded)
        total_loss = 0.0
        for step, (ids, labels, w) in enumerate(encoded):
            ids = ids.unsqueeze(0).to("cuda:0")
            labels = labels.unsqueeze(0).to("cuda:0")
            out = peft_model(input_ids=ids, labels=labels)
            task_loss = out.loss * w
            orth_loss = orthogonal_penalty(peft_model, prior_A) if lam_orth > 0 else torch.tensor(0.0, device="cuda:0")
            loss = (task_loss + lam_orth * orth_loss) / grad_accum
            loss.backward()
            total_loss += loss.item()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(encoded):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        print(f"  Epoch {ep+1}/{epochs} | avg_loss={total_loss/max(len(encoded),1):.4f}")

    peft_model.save_pretrained(out_dir)
    base_model.config.use_cache = True
    gpu_mins = (time.time() - t0) / 60.0
    del peft_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return gpu_mins
