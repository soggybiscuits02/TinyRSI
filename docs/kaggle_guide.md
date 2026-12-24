# TinyRSI on Kaggle — Hardware Engineering Guide

> Kaggle's free GPU envelope will break standard LLM pipelines if configured naively.
> This guide is the exact hardware reality TinyRSI v0 is engineered for.

---

## 1. The Hardware Envelope

| Spec | Reality & Trap | TinyRSI Engineering Fix |
|------|----------------|-------------------------|
| GPU options | T4 ×2 (16 GB ×2, Turing sm_75) or P100 (16 GB, Pascal sm_60) | Design for the *worst* case (P100): no BF16 tensor cores, no FlashAttention-2 |
| Compute capability | sm_75 / sm_60 | **Always** `torch.float16` + `attn_implementation="sdpa"`. Never BF16, never FA2 |
| VRAM | 16 GB per GPU | 4-bit NF4 base ≈ 2.6 GB → ~13 GB headroom for KV-cache, rollouts, O-LoRA grads |
| Session | 9–12 h max; 30 GPU-h/week | Atomic per-generation checkpoints; resumable across sessions |
| Internet | Off by default | Turn **On** for model/dataset downloads; cache to `/kaggle/working/` |

---

## 2. Model Loading (T4/P100 Safe)

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

BASE_MODEL_ID = "Qwen/Qwen3-4B"  # or Qwen/Qwen2.5-Coder-3B-Instruct for faster code iteration

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,   # critical for sm_75/sm_60
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0},              # pin to GPU 0; avoid cross-GPU overhead at 4B
    attn_implementation="sdpa",      # native PyTorch fast attention
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
model.config.use_cache = True
```

**Dual-GPU split:** run batched inference/rollouts on `cuda:0`; keep training/embedding isolated
(cleanly, without OOM fragmentation — `gc.collect(); torch.cuda.empty_cache()` between phases).
Do **not** use `device_map="auto"` sharding for a 4B model — it adds overhead for no benefit.

---

## 3. Notebook Setup

1. Create a new Kaggle Notebook → **Settings: Accelerator = GPU T4 ×2 (or P100), Internet = On**.
2. Open `notebooks/kaggle_v0_bootstrap.ipynb` (or push it with `tools/kaggle/kaggle-api.mjs`)
   and run cells in order:
   - **Cell 1:** dependency install.
   - **Cell 2:** hardware verification, pinned config, run workspace.
   - **Cell 3:** 4-tier splits (MBPP sanitized, hashed manifest) + subprocess oracle.
   - **Cell 4:** 4-bit base kernel load.
   - **Cell 5:** core operators (prompts, generation, frontier, CE-SCoRe, O-LoRA, UCB, bootstrap).
   - **Cell 6:** E0 frozen baseline on `anchor` + promo batch 0.
   - **Cell 7:** governed loop (generations 1–3, fresh promo gate batches, sealed audit) → `ledger.json`.
   - **Cell 8:** summary and artifact listing.
   With `RUN_GENERATIONS = 0`, cells 1–6 run E0 only.
3. Paste back E0 + `ledger.json` — the four checkpoints in `docs/benchmarks.md` §5 diagnose the bottleneck.

---

## 4. State & Checkpointing

```
/kaggle/working/tinyrsi_state/
├── adapters/          # gen_1/, gen_2/, … (each ~15–25 MB, rank-8 LoRA)
├── archive/           # promoted adapter lineage
├── splits/            # mbpp_4tier.json (hashed manifest)
├── logs/              # ledger.json, experiences.jsonl, bandit.json
└── registry/          # current.json (best-checkpoint pointer)
```

- **Atomic writes:** write to temp file → `os.rename()` (never partial files).
- **Resume:** on startup, if state exists, load ledger + archive and continue from `gen = len(ledger)+1`.
- **Save outputs:** Kaggle only persists `/kaggle/working/` for the session — download `ledger.json`
  + adapters at session end, or push as a Kaggle Dataset for cross-session persistence.

---

## 5. Failure-Mode Checklist

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `CUDA out of memory` during rollouts | Batch too large / KV-cache blowup | Reduce `batch_size` (8→4), `max_new_tokens` (512→384), enable grad checkpointing |
| `FlashAttention` / BF16 errors | Wrong attention/dtype for sm_75/sm_60 | `attn_implementation="sdpa"`, `float16` everywhere |
| `bitsandbytes` import failure | Version mismatch | `pip install -U "bitsandbytes>=0.45.0"`; restart kernel |
| Oracle hangs / timeouts | Untrusted code in-process | Subprocess isolation + `timeout_s=3.0` + `terminate()` (already in bootstrap) |
| Session dies mid-generation | 9–12 h limit | Atomic checkpoints per generation; resume on restart |
| Slow generation | `enable_thinking=True` on Qwen3 for all prompts | Hybrid: thinking-off for solve, thinking-on selectively for repair |
| Anchor drift > 4% | Replay too weak / $\lambda_{\text{orth}}$ too low | Raise replay to 45%, $\lambda_{\text{orth}}$ to 0.1; gate will rollback anyway |

---

## 6. Cost Estimates (Pilot)

| Phase | Est. GPU-minutes (T4) | Notes |
|-------|----------------------|-------|
| E0 baseline (anchor 25 + promo 60) | ~15–25 | Greedy, batch 8 |
| Frontier mining (25 tasks × $k{=}4$) | ~20–35 | Includes verification (CPU-bound) |
| CE-SCoRe repair batch | ~10–20 | Only on frontier/unsolved subset |
| O-LoRA train (2 epochs, ~40 examples) | ~10–20 | Rank-8, grad accumulation 4 |
| Gate eval (anchor + promo 60) | ~15–25 | Candidate adapter eval |
| **Per generation total** | **~70–125** | ≈ 1.2–2 GPU-h; 3 generations ≈ 4–6 GPU-h |

Budget accordingly against the 30 GPU-h/week limit. The UCB controller's job is to make each
GPU-minute count — watch `ΔR/GPU-min` in the ledger.

---

## 7. Scientific checkpoints (first `ledger.json`)

Before Absolute Zero task generation or GRPO/DAPO, record these four numbers:

1. **Discovery yield** (`frontier` + `repaired`): 20–40% of `dev_diag` in ZPD or rescued by
   CE-SCoRe. If `unsolved` dominates, set `enable_thinking=True` only on `REPAIR_TEMPLATE`.
2. **Amortization gain:** greedy pass@1 on unseen `promo_gate` after training on
   `repaired_amortized` + `frontier_win`.
3. **Anchor stability:** O-LoRA keeps `cand_anchor` within ±2–4% of E0 (gate $\epsilon=0.04$).
4. **Compute efficiency:** `FISHER_REPAIR_OLORA` ($k=4$) vs `DEEP_K8_REPAIR_OLORA` ($k=8$) —
   does $k=8$ buy enough extra verified repairs to justify ~2× rollout minutes?

Paste E0 + `ledger.json` into the repo (or chat). There is **no Kaggle MCP** in Arena Agent Mode;
the agent cannot attach a Kaggle API key or drive T4 sessions remotely from that mode.

For local OpenCode sessions, the repo ships a Kaggle automation path: the project skill
[`../.opencode/skills/kaggle/SKILL.md`](../.opencode/skills/kaggle/SKILL.md), REST helpers in
[`../tools/kaggle/`](../tools/kaggle/README.md) (`kaggle-api.mjs`, `poll-and-get.mjs`,
`gpu-notebook.ipynb`), and an optional Kaggle MCP entry in `../.opencode/opencode.json`.
Set `KAGGLE_API_TOKEN` (or use `~/.kaggle/access_token`) and push/poll kernels with the helpers;
the hosted MCP endpoint (`https://www.kaggle.com/mcp`) requires interactive OAuth and does not
accept the `KGAT_...` token non-interactively via `mcp-remote`.

---

## 8. Canonical runnable source

Do not maintain a second copy of Cells 1–5 in markdown. The runnable source is:

`notebooks/kaggle_v0_bootstrap.py` (canonical `# %%` source) and the generated
`notebooks/kaggle_v0_bootstrap.ipynb` (regenerate with `python scripts/build_kaggle_notebook.py`).

Importable cores (tested without GPU): oracle, splits, Fisher/UCB, host gate.
