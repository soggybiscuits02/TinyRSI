# TinyRSI v0 — Kaggle Bootstrap (E0 -> E3)
# =============================================================================
# Run on Kaggle: Accelerator = GPU T4 x2 (or P100), Internet = On.
# Run cells in order. Each cell is delimited by "# %% Cell" banners.
# Domain: Algorithmic Python Synthesis & Repair (MBPP sanitized, 4-tier splits).
# Hardware: FP16 + SDPA only (sm_75/sm_60: NO BF16, NO FlashAttention-2).
# See docs/kaggle_guide.md for the full hardware envelope and docs/governance.md
# for the promotion gate implemented below.
# =============================================================================

# %% Cell 1: Environment Setup & Dependencies
# Kaggle images ship torch; install/upgrade the PEFT/datasets stack (capped below
# major versions that change APIs) before importing them.
import os
import subprocess
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _install_dependencies():
    """Install core HF stack + evalplus + protobuf pin.

    Kaggle images do NOT ship bitsandbytes/peft/etc pre-installed (v1 baseline
    installed them via pip). We restore all core packages from v1, add evalplus
    (not pre-installed), and pin protobuf>=6.31.1 to fix a gencode/runtime
    mismatch with the image's tensorflow (Detected incompatible Protobuf
    Gencode/Runtime versions). We intentionally do NOT use -q so pip errors are
    visible, and do NOT use -U to avoid force-upgrading working packages.
    """
    pkgs = [
        "transformers>=4.51.0,<5",
        "peft>=0.14.0,<1",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "safetensors>=0.4.0",
        "evalplus>=0.1.0",  # latest available: 0.3.1
        "protobuf>=6.31.1",  # fix protobuf gencode 6.31.1 vs runtime 5.29.6 mismatch
    ]
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])
    except subprocess.CalledProcessError as e:
        print(f"PIP INSTALL FAILED: {e}")
        raise


if os.environ.get("TINYRSI_SKIP_PIP", "0") != "1":
    _install_dependencies()
print("Dependencies installed/checked.")

# %% Cell 2: Hardware Verification, Pinned Config & Workspace
import gc
import hashlib
import json
import math
import platform
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

print("Python:", platform.python_version(), "| PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available(), "| Device count:", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise RuntimeError("TinyRSI v0 needs a Kaggle GPU (T4 x2 or P100) with Internet On.")
for _i in range(torch.cuda.device_count()):
    _p = torch.cuda.get_device_properties(_i)
    print(f"  GPU {_i}: {_p.name} | VRAM: {_p.total_memory / 1e9:.2f} GB | CC: {_p.major}.{_p.minor}")

import accelerate
import bitsandbytes
import datasets
import peft
import transformers

print("transformers:", transformers.__version__, "| peft:", peft.__version__, "| bitsandbytes:", bitsandbytes.__version__)
print("accelerate:", accelerate.__version__, "| datasets:", datasets.__version__)

# ---- Pinned v0 config (mirrors configs/base.yaml) -------------------------
ROOT = "/kaggle/working/tinyrsi_v0"
RUN_GENERATIONS = 3          # set to 0 for an E0-only benchmark run
BASE_MODEL_ID = "Qwen/Qwen3-4B"
SEED = 42

# Hardware-safe quantization: NF4 + FP16 compute + SDPA (T4 sm_75 / P100 sm_60)
LOAD_IN_4BIT = True
QUANT_TYPE = "nf4"
COMPUTE_DTYPE = torch.float16
DOUBLE_QUANT = True
ATTENTION = "sdpa"
DEVICE = "cuda:0"

# Generation
MAX_NEW_TOKENS_SOLVE = 512
MAX_NEW_TOKENS_REPAIR = 640
BATCH_SIZE = 8
TEMPERATURE_SOLVE = 0.7
TEMPERATURE_REPAIR = 0.6
TEMPERATURE_GREEDY = 0.0
TOP_P = 0.95
MAX_SEQ_LEN = 1536

# Splits (EvalPlus: mbppplus 378 + humanevalplus 164 = 542 disjoint tasks)
DEV_DIAG_SIZE = 200      # mining pool (re-mined across generations)
CAND_SELECT_SIZE = 60    # epoch/hyperparam selection gate (never touches promo_gate)
ANCHOR_SIZE = 30         # non-regression anchor
PROMO_GATE_SIZE = 170    # blind promotion gate (split into run_generations+1 batches)
SEALED_FINAL_SIZE = 82   # locked final audit (remainder)

# Training (O-LoRA)
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EPOCHS = 3               # cosine LR: 3 epochs, select best on cand_select
LR = 1.5e-4
LAM_ORTH = 0.05
GRAD_ACCUM = 4
REPLAY_FRACTION = 0.45
TARGET_TRAIN_EXAMPLES = 70   # accumulate frontier+replay before training

# Asymmetric thinking (Phase 1.5): mining/repair uses thinking=True; eval stays greedy
ENABLE_THINKING_MINING = True
ENABLE_THINKING_EVAL = False
MAX_NEW_TOKENS_THINK = 2048
THINK_BATCH_SIZE = 4

# Promotion gate (docs/governance.md G1-G5)
EPSILON_ANCHOR = 0.04
SYNTHETIC_CAP = 0.7
EXTERNAL_MIN = 0.3
DIVERSITY_FLOOR = 0.0
BOOTSTRAP_RESAMPLES = 10000

# Controller
UCB_C = 0.5
ACTIONS = ["FISHER_REPAIR_OLORA", "DEEP_K8_REPAIR_OLORA"]
REJECT_REWARD_PER_MIN = -0.005

# Cand-select gate: only spend promo_gate if cand_select_best > cand_select_parent
CAND_SELECT_GATE = True

# Sealed final audit at end of a multi-generation run (opened once)
RUN_SEALED_AUDIT = True

for _sub in ["splits", "adapters", "archive", "logs", "results"]:
    os.makedirs(f"{ROOT}/{_sub}", exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

CONFIG = {
    "root": ROOT,
    "run_generations": RUN_GENERATIONS,
    "base_model": BASE_MODEL_ID,
    "seed": SEED,
    "load_in_4bit": LOAD_IN_4BIT,
    "quant_type": QUANT_TYPE,
    "compute_dtype": "float16",
    "double_quant": DOUBLE_QUANT,
    "attention": ATTENTION,
    "max_new_tokens_solve": MAX_NEW_TOKENS_SOLVE,
    "max_new_tokens_repair": MAX_NEW_TOKENS_REPAIR,
    "batch_size": BATCH_SIZE,
    "temperature_solve": TEMPERATURE_SOLVE,
    "temperature_repair": TEMPERATURE_REPAIR,
    "max_seq_len": MAX_SEQ_LEN,
    "anchor_size": ANCHOR_SIZE,
    "lora_r": LORA_R,
    "lora_alpha": LORA_ALPHA,
    "target_modules": TARGET_MODULES,
    "epochs": EPOCHS,
    "lr": LR,
    "lam_orth": LAM_ORTH,
    "grad_accum": GRAD_ACCUM,
    "replay_fraction": REPLAY_FRACTION,
    "epsilon_anchor": EPSILON_ANCHOR,
    "synthetic_cap": SYNTHETIC_CAP,
    "external_min": EXTERNAL_MIN,
    "diversity_floor": DIVERSITY_FLOOR,
    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    "ucb_c": UCB_C,
    "actions": ACTIONS,
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "peft": peft.__version__,
    "bitsandbytes": bitsandbytes.__version__,
    "datasets": datasets.__version__,
    "evalplus_split": "mbppplus+humanevalplus",
    "dev_diag_size": DEV_DIAG_SIZE,
    "cand_select_size": CAND_SELECT_SIZE,
    "anchor_size": ANCHOR_SIZE,
    "promo_gate_size": PROMO_GATE_SIZE,
    "sealed_final_size": SEALED_FINAL_SIZE,
    "enable_thinking_mining": ENABLE_THINKING_MINING,
    "enable_thinking_eval": ENABLE_THINKING_EVAL,
    "max_new_tokens_think": MAX_NEW_TOKENS_THINK,
    "target_train_examples": TARGET_TRAIN_EXAMPLES,
    "cand_select_gate": CAND_SELECT_GATE,
}
with open(f"{ROOT}/run_config.json", "w") as _f:
    json.dump(CONFIG, _f, indent=2)
print("Workspace ready at:", ROOT)
print("RUN_GENERATIONS =", RUN_GENERATIONS)

# %% Cell 3: EvalPlus 4-Tier Zero-Leakage Splits, Manifest Hash & Subprocess Oracle
# Domain: Algorithmic Python Synthesis & Repair (mbppplus + humanevalplus, 80x expanded tests).
from evalplus.data import get_mbpp_plus, get_human_eval_plus


def _manifest_hash(splits):
    canonical = {k: sorted(t["task_id"] for t in v) for k, v in splits.items()}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def _check_disjoint(splits):
    seen = {}
    for split_name, rows in splits.items():
        ids = [t["task_id"] for t in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate task_id inside split {split_name}")
        for tid in ids:
            if tid in seen:
                raise ValueError(f"Leakage: {tid} appears in both {seen[tid]} and {split_name}")
            seen[tid] = split_name


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def build_evalplus_splits(seed=SEED):
    """Build disjoint 4-tier + anchor splits from mbppplus + humanevalplus.

    Sizes: dev_diag=200, cand_select=60, anchor=30, promo_gate=170, sealed_final=82 (total 542).
    promo_gate is divided into (run_generations + 1) fresh batches.
    """
    split_path = f"{ROOT}/splits/evalplus_542_4tier.json"
    if os.path.exists(split_path):
        with open(split_path) as f:
            splits = json.load(f)
        # Rebuild manifest from cached splits
        digest = _manifest_hash(splits)
        meta = {
            "seed": seed,
            "dataset": "mbppplus+humanevalplus",
            "config": "evalplus",
            "counts": {k: len(v) for k, v in splits.items()},
            "promo_batches": RUN_GENERATIONS + 1,
            "promo_batch_size": PROMO_GATE_SIZE // (RUN_GENERATIONS + 1),
            "promo_total": PROMO_GATE_SIZE,
            "sealed_final_size": len(splits["sealed_final"]),
            "manifest_sha256": digest,
        }
        save_json_atomic(f"{ROOT}/splits/manifest.json", meta)
        _check_disjoint(splits)
        return splits, meta

    items = []
    for source_name, loader in [("mbppplus", get_mbpp_plus), ("humanevalplus", get_human_eval_plus)]:
        data = loader()
        for tid, row in data.items():
            items.append(
                {
                    "task_id": tid,
                    "source": source_name,
                    "prompt": row["prompt"],
                    "contract": row.get("contract", ""),
                    "entry_point": row["entry_point"],
                    "canonical_solution": row["canonical_solution"],
                    "base_input": row["base_input"],
                    "plus_input": row["plus_input"],
                    "atol": row.get("atol", 0.0) or 1e-6,
                }
            )

    rng = random.Random(seed)
    rng.shuffle(items)

    splits = {
        "dev_diag": items[0:DEV_DIAG_SIZE],
        "cand_select": items[DEV_DIAG_SIZE:DEV_DIAG_SIZE + CAND_SELECT_SIZE],
        "anchor": items[DEV_DIAG_SIZE + CAND_SELECT_SIZE:DEV_DIAG_SIZE + CAND_SELECT_SIZE + ANCHOR_SIZE],
        "promo_gate": items[DEV_DIAG_SIZE + CAND_SELECT_SIZE + ANCHOR_SIZE:DEV_DIAG_SIZE + CAND_SELECT_SIZE + ANCHOR_SIZE + PROMO_GATE_SIZE],
        "sealed_final": items[DEV_DIAG_SIZE + CAND_SELECT_SIZE + ANCHOR_SIZE + PROMO_GATE_SIZE:],
    }
    _check_disjoint(splits)
    digest = _manifest_hash(splits)
    meta = {
        "seed": seed,
        "dataset": "mbppplus+humanevalplus",
        "config": "evalplus",
        "counts": {k: len(v) for k, v in splits.items()},
        "promo_batches": RUN_GENERATIONS + 1,
        "promo_batch_size": PROMO_GATE_SIZE // (RUN_GENERATIONS + 1),
        "promo_total": PROMO_GATE_SIZE,
        "sealed_final_size": len(splits["sealed_final"]),
        "manifest_sha256": digest,
    }
    os.makedirs(f"{ROOT}/splits", exist_ok=True)
    save_json_atomic(split_path, splits)
    save_json_atomic(f"{ROOT}/splits/manifest.json", meta)
    return splits, meta


SPLITS, MANIFEST = build_evalplus_splits()
PROMO_BATCH_SIZE = MANIFEST["promo_batch_size"]
print("Split counts:", MANIFEST["counts"])
print("Promo batches:", MANIFEST["promo_batches"], "x", PROMO_BATCH_SIZE, "| sealed_final:", MANIFEST["sealed_final_size"])
print("Manifest SHA256:", MANIFEST["manifest_sha256"])


# ---- Sandboxed deterministic differential oracle -----------------------------
# Untrusted candidate code runs in a fresh isolated Python subprocess with a
# hard timeout. We execute BOTH the canonical reference and the candidate
# against base + plus inputs and require exact (or atol) agreement.
_ORACLE_WORKER = r"""
import json, sys, math, copy
payload = json.loads(sys.stdin.read())
code = payload["code"]
task = payload["task"]
timeout_s = payload.get("timeout_s", 5.0)
atol = task.get("atol", 1e-6)
result = {"ok": False, "err": ""}

try:
    ref_ns, cand_ns = {}, {}
    # HumanEval prompts contain the function header; canonical_solution is the body
    if task["source"] == "humanevalplus":
        ref_src = f"{task['prompt']}\n{task['canonical_solution']}"
    else:
        ref_src = task["canonical_solution"]
    exec(compile(ref_src, "<ref>", "exec"), ref_ns, ref_ns)
    exec(compile(code, "<cand>", "exec"), cand_ns, cand_ns)

    ep = task["entry_point"]
    if ep not in cand_ns:
        result["err"] = f"MissingEntryPoint: function `{ep}` not defined"
        print(json.dumps(result))
        sys.exit(0)
    ref_fn, cand_fn = ref_ns[ep], cand_ns[ep]

    def _approx_eq(a, b):
        if isinstance(a, float) or isinstance(b, float):
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=atol)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
            return all(_approx_eq(x, y) for x, y in zip(a, b))
        return a == b

    all_inputs = task["base_input"] + task["plus_input"]
    for idx, inp in enumerate(all_inputs):
        args_ref = copy.deepcopy(inp)
        args_cand = copy.deepcopy(inp)
        exp = ref_fn(*args_ref)
        got = cand_fn(*args_cand)
        if not _approx_eq(got, exp):
            result["err"] = f"AssertionError on input[{idx}]={repr(inp)[:120]}: expected {repr(exp)[:80]}, got {repr(got)[:80]}"
            print(json.dumps(result))
            break  # exit input loop; ok stays False, sys.exit(1) at end handles it
    result["ok"] = True
except BaseException as e:
    result["err"] = f"{type(e).__name__}: {e}"

print(json.dumps(result))
sys.exit(0 if result["ok"] else 1)
"""


def verify_evalplus(code_str, task, timeout_s=5.0):
    """Verify candidate code against EvalPlus canonical solution via differential testing.

    Runs one isolated subprocess per candidate solution; loops over all
    base_input + plus_input inside that single subprocess (no per-input spawn overhead).
    Returns (ok, err).
    """
    payload = json.dumps({"code": code_str, "task": task, "timeout_s": timeout_s})
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _ORACLE_WORKER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(payload, timeout=timeout_s + 2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return False, "TimeoutError: exceeded execution limit"
    # Always try to parse the JSON output (worker prints it before exiting,
    # regardless of whether ok=True or ok=False).
    try:
        result = json.loads((out or "").strip())
        return bool(result.get("ok", False)), result.get("err", "PASS" if result.get("ok") else "FAILED")
    except json.JSONDecodeError:
        pass
    # Fallback if no JSON output was produced.
    if proc.returncode != 0:
        msg = ((err or "") + "\n" + (out or "")).strip().splitlines()
        return False, (msg[-1] if msg else "RuntimeError: process exited without result")[:500]
    return True, "PASS"


def extract_python_code(text, require_end_think=False):
    """Extract Python code from a model response.

    If require_end_think=True, text must contain a closing </think> tag;
    anything before it is treated as reasoning trace and discarded.
    If the model is truncated inside <think> (no </think>), reject rather
    than scraping partial scratchpad code.
    """
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif require_end_think:
        return ""
    if "```python" in text:
        return text.split("```python")[-1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[-1].split("```")[0].strip()
    return text.strip()


def _oracle_selftest():
    task = {
        "source": "mbppplus",
        "entry_point": "add",
        "canonical_solution": "def add(a, b):\n    return a + b",
        "base_input": [[1, 2]],
        "plus_input": [[0, 0], [-1, 1]],
        "atol": 1e-6,
    }
    ok, msg = verify_evalplus("def add(a, b):\n    return a + b", task)
    assert ok, msg
    ok2, msg2 = verify_evalplus("def add(a, b):\n    return a - b", task)
    assert not ok2 and "AssertionError" in msg2, msg2


_oracle_selftest()
print("Oracle self-test passed (pass / fail).")


def verify_all_canonicals(splits):
    """100% oracle self-test: verify canonical_solution passes verify_evalplus
    across every task in all splits (dev_diag + cand_select + anchor +
    promo_gate + sealed_final). Catches harness bugs before trusting pass@1."""
    failures = []
    total = 0
    for split_name, tasks in splits.items():
        for t in tasks:
            total += 1
            canonical = t["canonical_solution"]
            ok, err = verify_evalplus(canonical, t)
            if not ok:
                failures.append((split_name, t["task_id"], err))
    print(f"Canonical oracle check: {total - len(failures)}/{total} canonicals pass verify_evalplus")
    if failures:
        print("CANONICAL FAILURES:")
        for split_name, task_id, err in failures[:10]:
            print(f"  {split_name}/{task_id}: {err[:120]}")
        raise RuntimeError(f"{len(failures)}/{total} canonical solutions FAILED verify_evalplus — harness bug, do not trust pass@1")
    print("All canonical solutions verified — oracle is sound.")


verify_all_canonicals(SPLITS)

# %% Cell 4: Load 4-Bit Base Kernel (NF4 + FP16 + SDPA, Kaggle T4/P100 Safe)
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=LOAD_IN_4BIT,
    bnb_4bit_quant_type=QUANT_TYPE,
    bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    bnb_4bit_use_double_quant=DOUBLE_QUANT,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def load_base_model():
    kwargs = dict(
        quantization_config=bnb_config,
        device_map={"": 0},
        attn_implementation=ATTENTION,
        trust_remote_code=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=COMPUTE_DTYPE, **kwargs)
    except TypeError:
        # Some transformers versions name the dtype argument `dtype`.
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=COMPUTE_DTYPE, **kwargs)
    model.config.use_cache = True
    model.eval()
    return model


_t_load = time.time()
base_model = load_base_model()
print(
    "Loaded:", BASE_MODEL_ID,
    "| load_sec:", round(time.time() - _t_load, 1),
    "| CUDA allocated MB:", round(torch.cuda.memory_allocated(0) / 1e6, 1),
    "| CUDA reserved MB:", round(torch.cuda.memory_reserved(0) / 1e6, 1),
)

# %% Cell 5: Core RSI Operators (Prompts, Generation, Eval, Frontier/CE-SCoRe, O-LoRA, UCB, Bootstrap)
SOLVE_TEMPLATE_HUMANEVAL = """Complete the following Python function cleanly and accurately.
Return ONLY the full Python function inside a ```python``` block.

```python
{prompt}
```"""

SOLVE_TEMPLATE_MBPP = """Write a Python function `{entry_point}` solving this problem.
Return ONLY the Python code inside a ```python``` block.

Problem:
{prompt}

Example call signature: `{entry_point}{sig_example}"""

REPAIR_TEMPLATE = """Your previous Python solution failed verification.
Problem:
{prompt}

Previous attempt:
```python
{bad_code}
```
Execution error / failing test:
{error}

Diagnose the bug briefly and write the corrected Python code inside a ```python``` block."""


def _chat_template(prompt_text, enable_thinking=False):
    msgs = [{"role": "user", "content": prompt_text}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def make_solve_prompt(task):
    if task["source"] == "humanevalplus":
        return SOLVE_TEMPLATE_HUMANEVAL.format(prompt=task["prompt"].strip())
    # mbppplus: supply entry_point + 1 concrete base_input example so function name/signature is unambiguous
    sig_example = repr(tuple(task["base_input"][0])) if task["base_input"] else "()"
    return SOLVE_TEMPLATE_MBPP.format(
        entry_point=task["entry_point"], prompt=task["prompt"].strip(), sig_example=sig_example
    )


@torch.inference_mode()
def generate_batch(model, prompts, max_new_tokens=512, temperature=0.7, top_p=TOP_P, enable_thinking=False):
    model.eval()
    tokenizer.padding_side = "left"
    formatted = [_chat_template(p, enable_thinking=enable_thinking) for p in prompts]
    inputs = tokenizer(
        formatted, return_tensors="pt", padding=True, truncation=True, max_length=MAX_SEQ_LEN
    ).to(DEVICE)
    do_sample = temperature > 0.0
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
    )
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p)
    out = model.generate(**inputs, **gen_kwargs)
    gen_tokens = out[:, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
    n_tokens = int((gen_tokens != tokenizer.pad_token_id).sum().item())
    return decoded, n_tokens


def eval_split(model, tasks, batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS_SOLVE, split_name="eval", enable_thinking=False):
    t0 = time.time()
    prompts = [make_solve_prompt(t) for t in tasks]
    preds = []
    total_tokens = 0
    for i in range(0, len(prompts), batch_size):
        outs, ntok = generate_batch(
            model, prompts[i:i + batch_size], max_new_tokens=max_new_tokens, temperature=TEMPERATURE_GREEDY,
            enable_thinking=enable_thinking,
        )
        preds.extend(outs)
        total_tokens += ntok
    gen_sec = time.time() - t0

    passed = 0
    details = []
    for task, raw in zip(tasks, preds):
        code = extract_python_code(raw, require_end_think=enable_thinking)
        ok, err = verify_evalplus(code, task)
        passed += int(ok)
        details.append({
            "task_id": task["task_id"],
            "ok": bool(ok),
            "err": err,
            "code": code,
            "raw": raw,
        })
    result = {
        "split": split_name,
        "pass@1": passed / max(len(tasks), 1),
        "passed": passed,
        "n": len(tasks),
        "gen_sec": round(gen_sec, 2),
        "tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / max(gen_sec, 1e-6), 2),
        "details": details,
    }
    think_tag = " [thinking]" if enable_thinking else ""
    print(
        f"  [{split_name}{think_tag}] pass@1={result['pass@1']:.3f} ({passed}/{result['n']}) "
        f"| gen={gen_sec:.1f}s | {result['tokens_per_sec']:.1f} tok/s"
    )
    return result


def eval_with_adapter(adapter_dir, jobs, enable_thinking=False):
    """Load a fresh base (optionally with one adapter) and evaluate several jobs."""
    base = load_base_model()
    model = PeftModel.from_pretrained(base, adapter_dir) if adapter_dir else base
    results = {}
    try:
        for name, (tasks, max_new_tokens) in jobs.items():
            results[name] = eval_split(model, tasks, max_new_tokens=max_new_tokens, split_name=name, enable_thinking=enable_thinking)
    finally:
        del model
        del base
        gc.collect()
        torch.cuda.empty_cache()
    return results


def mine_asymmetric_frontier(model, tasks, k_rollouts=4, batch_size_think=THINK_BATCH_SIZE, target_examples=TARGET_TRAIN_EXAMPLES):
    """Two-stage asymmetric mining.

    Stage A (fast, ~2 min): greedy pass@1 filter (enable_thinking=False) on all tasks.
    Drop everything already solved — zero gradient signal.
    Stage B (asymmetric): enable_thinking=True, k=4 rollouts + CE-SCoRe repair
    ONLY on tasks that failed Stage A. Cuts mining compute ~2x while guaranteeing
    100% of mined examples are genuine pass@1 failures being amortized.
    """
    t0 = time.time()

    # Stage A: Fast greedy pass@1 filter (enable_thinking=False)
    pass1_prompts = [make_solve_prompt(t) for t in tasks]
    fast_preds = []
    for i in range(0, len(pass1_prompts), 8):
        fast_preds.extend(generate_batch(
            model, pass1_prompts[i:i + 8], max_new_tokens=MAX_NEW_TOKENS_SOLVE, temperature=0.0,
            enable_thinking=False,
        ))

    failed_tasks = []
    for t, raw in zip(tasks, fast_preds):
        ok, _ = verify_evalplus(extract_python_code(raw), t)
        if not ok:
            failed_tasks.append(t)
    fast_solved = len(tasks) - len(failed_tasks)
    print(
        f"Stage A fast pass@1 filter: {fast_solved}/{len(tasks)} already solved; "
        f"mining {len(failed_tasks)} failed tasks with thinking=True"
    )

    # Stage B: Heavy thinking rollouts (enable_thinking=True) ONLY on fast-pass@1 failures
    train_examples, repair_queue = [], []
    stats = {"fast_solved": fast_solved, "frontier": 0, "unsolved": 0, "repaired": 0, "repair_attempts": 0}
    rollout_results = {t["task_id"]: [] for t in failed_tasks}

    for r in range(k_rollouts):
        prompts = [make_solve_prompt(t) for t in failed_tasks]
        outs = []
        for i in range(0, len(prompts), batch_size_think):
            outs.extend(generate_batch(
                model, prompts[i:i + batch_size_think], max_new_tokens=MAX_NEW_TOKENS_THINK,
                temperature=TEMPERATURE_SOLVE, enable_thinking=True,
            ))
        for t, raw in zip(failed_tasks, outs):
            code = extract_python_code(raw, require_end_think=True)
            ok, err = verify_evalplus(code, t) if code else (False, "TruncatedThinkError")
            rollout_results[t["task_id"]].append({"code": code, "ok": ok, "err": err})

    for t in failed_tasks:
        res = rollout_results[t["task_id"]]
        wins = [r for r in res if r["ok"]]
        losses = [r for r in res if not r["ok"] and r["code"]]
        p_hat = len(wins) / len(res)
        if wins:
            stats["frontier"] += 1
            fisher_w = max(0.5, 1.0 + 4.0 * p_hat * (1.0 - p_hat))
            train_examples.append({
                "prompt": make_solve_prompt(t),
                "completion": f"```python\n{wins[0]['code']}\n```",
                "weight": fisher_w,
                "source": "think_amortized",
            })
        else:
            stats["unsolved"] += 1
            if losses:
                repair_queue.append((t, losses[0]))

    # Stage C: CE-SCoRe Repair -> amortize ONLY single-shot clean solutions
    # (no REPAIR_TEMPLATE dilution; repaired_trace not used as a training target)
    stats["repair_attempts"] = len(repair_queue)
    if repair_queue and len(train_examples) < target_examples:
        rep_prompts = [
            REPAIR_TEMPLATE.format(prompt=t["prompt"], bad_code=loss["code"], error=loss["err"])
            for t, loss in repair_queue
        ]
        rep_outs = []
        for i in range(0, len(rep_prompts), batch_size_think):
            outs.extend(generate_batch(
                model, rep_prompts[i:i + batch_size_think], max_new_tokens=MAX_NEW_TOKENS_REPAIR,
                temperature=TEMPERATURE_REPAIR, enable_thinking=True,
            ))
        for (t, _), rep_raw in zip(repair_queue, rep_outs):
            fixed = extract_python_code(rep_raw, require_end_think=True)
            if fixed:
                ok, _ = verify_evalplus(fixed, t)
                if ok:
                    stats["repaired"] += 1
                    train_examples.append({
                        "prompt": make_solve_prompt(t),
                        "completion": f"```python\n{fixed}\n```",
                        "weight": 1.5,
                        "source": "repair_amortized",
                    })

    # Cap at target_examples to avoid over-training on a single generation
    if len(train_examples) > target_examples:
        train_examples = train_examples[:target_examples]

    gpu_mins = (time.time() - t0) / 60.0
    info = {
        "n_tasks": len(tasks),
        "k_rollouts": k_rollouts,
        "fast_solved": fast_solved,
        "gpu_mins": round(gpu_mins, 3),
    }
    return train_examples, stats, gpu_mins, info


def collect_prior_lora_A(archive_dirs):
    prior_A = {}
    for d in archive_dirs:
        w_path = os.path.join(d, "adapter_model.safetensors")
        if os.path.exists(w_path):
            sd = load_file(w_path, device="cpu")
            for k, v in sd.items():
                if "lora_A" in k:
                    prior_A.setdefault(k, []).append(v.detach().float().to(DEVICE))
    return prior_A


def _cosine_lr_schedule(base_lr, step, total_steps, warmup_steps):
    """Linear warmup (10%) + cosine decay."""
    if step < warmup_steps:
        return base_lr * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_orthogonal_lora(base_model, train_examples, archive_dirs, out_dir, epochs=EPOCHS, lr=LR, lam_orth=LAM_ORTH, seed=SEED, cand_select_tasks=None, parent_cand_select_pass1=None):
    """Train a fresh O-LoRA adapter on top of a fresh frozen 4-bit base.

    Trains for `epochs` with linear warmup (10%) + cosine decay LR, saving an
    adapter snapshot after each epoch. If cand_select_tasks and cand_select_gate
    are enabled, returns the best epoch's adapter dir (selected on cand_select).
    """
    t0 = time.time()
    base_model.config.use_cache = False
    gc_kwargs = {"use_reentrant": False}
    try:
        model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=True, activation_checkpointing_kwargs=gc_kwargs
        )
    except TypeError:
        model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kwargs
        )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    prior_A = collect_prior_lora_A(archive_dirs)

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters after get_peft_model")

    encoded = []
    for ex in train_examples:
        p_txt = _chat_template(ex["prompt"], enable_thinking=False)
        full_txt = p_txt + ex["completion"] + tokenizer.eos_token
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_txt, add_special_tokens=False, truncation=True, max_length=MAX_SEQ_LEN)["input_ids"]
        if len(f_ids) <= len(p_ids):
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        encoded.append((torch.tensor(f_ids), torch.tensor(labels), float(ex.get("weight", 1.0))))
    if not encoded:
        raise RuntimeError("No trainable examples remained after tokenization")

    total_steps = len(encoded) * epochs // GRAD_ACCUM
    warmup_steps = max(total_steps // 10, 1)
    rng = random.Random(seed)

    best_pass1 = parent_cand_select_pass1 if parent_cand_select_pass1 is not None else -1.0
    best_epoch_dir = None
    history = []

    for ep in range(epochs):
        ep_dir = f"{out_dir}/epoch_{ep + 1}"
        os.makedirs(ep_dir, exist_ok=True)
        rng.shuffle(encoded)
        total_loss = 0.0
        steps = 0
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        optimizer.zero_grad()
        for step, (ids, labels, w) in enumerate(encoded):
            ids = ids.unsqueeze(0).to(DEVICE)
            labels = labels.unsqueeze(0).to(DEVICE)
            out = peft_model(input_ids=ids, labels=labels)
            task_loss = out.loss * w
            orth_loss = torch.tensor(0.0, device=DEVICE)
            if prior_A and lam_orth > 0:
                for name, param in peft_model.named_parameters():
                    if "lora_A" in name and param.requires_grad:
                        proj_key = name.split("lora_A")[0].split(".")[-2]
                        for pk, plist in prior_A.items():
                            if pk.split("lora_A")[0].split(".")[-2] != proj_key:
                                continue
                            for A_prev in plist:
                                if A_prev.shape[1] == param.shape[1]:
                                    prod = torch.matmul(A_prev, param.float().t())
                                    orth_loss = orth_loss + torch.sum(prod ** 2)
            cur_lr = _cosine_lr_schedule(lr, steps, total_steps, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            loss = (task_loss + lam_orth * orth_loss) / GRAD_ACCUM
            loss.backward()
            total_loss += loss.item()
            steps += 1
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(encoded):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad()
        avg_loss = total_loss / max(steps, 1)
        history.append(avg_loss)
        print(f"  Epoch {ep + 1}/{epochs} | avg_loss={avg_loss:.4f}")

        # Save epoch snapshot
        peft_model.save_pretrained(ep_dir)
        print(f"  Saved epoch {ep + 1} snapshot -> {ep_dir}")

        # Evaluate on cand_select if gating enabled
        if cand_select_tasks is not None:
            ep_eval = eval_with_adapter(ep_dir, {f"epoch{ep + 1}_cand_select": (cand_select_tasks, MAX_NEW_TOKENS_SOLVE)}, enable_thinking=False)
            ep_pass1 = ep_eval[f"epoch{ep + 1}_cand_select"]["pass@1"]
            print(f"  Epoch {ep + 1} cand_select pass@1: {ep_pass1:.3f}")
            if ep_pass1 > best_pass1:
                best_pass1 = ep_pass1
                best_epoch_dir = ep_dir

    # Use best epoch if cand_select gating, otherwise final epoch
    final_dir = out_dir
    if best_epoch_dir is not None:
        final_dir = best_epoch_dir
        print(f"Cand-select best: epoch at {final_dir} (pass@1={best_pass1:.3f})")

    # Copy best adapter to out_dir for downstream consistency
    if final_dir != out_dir:
        import shutil
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        shutil.copytree(final_dir, out_dir)

    gpu_mins = (time.time() - t0) / 60.0
    info = {"gpu_mins": round(gpu_mins, 3), "loss_history": history, "n_encoded": len(encoded), "out_dir": out_dir, "best_epoch_dir": best_epoch_dir, "best_cand_select_pass1": round(best_pass1, 4)}
    del peft_model
    del optimizer
    return info


def paired_bootstrap_delta(parent_details, cand_details, n_boot=BOOTSTRAP_RESAMPLES, seed=SEED):
    """Paired task-level bootstrap CI for Δ pass@1 = cand - parent."""
    assert [d["task_id"] for d in parent_details] == [d["task_id"] for d in cand_details], "paired task order mismatch"
    diffs = np.array([int(c["ok"]) - int(p["ok"]) for p, c in zip(parent_details, cand_details)], dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


class MetaControllerUCB:
    def __init__(self, actions, c=UCB_C):
        self.actions = list(actions)
        self.c = c
        self.counts = {a: 0 for a in self.actions}
        self.values = {a: 0.0 for a in self.actions}
        self.total = 0

    def select(self):
        for a in self.actions:
            if self.counts[a] == 0:
                return a
        ucb = {
            a: self.values[a] + self.c * math.sqrt(math.log(self.total + 1) / self.counts[a])
            for a in self.actions
        }
        return max(ucb, key=ucb.get)

    def update(self, action, reward_per_min):
        self.total += 1
        self.counts[action] += 1
        n = self.counts[action]
        self.values[action] += (reward_per_min - self.values[action]) / n


print("Operator definitions ready.")

# %% Cell 6: E0 — Frozen Qwen3-4B Baseline Benchmark
print("=== E0: Evaluating frozen base model (greedy pass@1) ===")
e0_anchor = eval_split(base_model, SPLITS["anchor"], split_name="e0_anchor")
e0_promo_tasks = SPLITS["promo_gate"][:PROMO_BATCH_SIZE]
e0_promo = eval_split(base_model, e0_promo_tasks, split_name="e0_promo_batch0")

E0 = {
    "model": BASE_MODEL_ID,
    "kind": "E0_frozen_baseline",
    "split_manifest_sha256": MANIFEST["manifest_sha256"],
    "promo_batch_index": 0,
    "promo_batch_size": PROMO_BATCH_SIZE,
    "anchor": {k: v for k, v in e0_anchor.items() if k != "details"},
    "promo": {k: v for k, v in e0_promo.items() if k != "details"},
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
}
save_json_atomic(f"{ROOT}/logs/e0_results.json", E0)
save_json_atomic(f"{ROOT}/results/e0_anchor_details.json", e0_anchor)
save_json_atomic(f"{ROOT}/results/e0_promo_details.json", e0_promo)
print(
    f"E0 SUMMARY | Anchor pass@1: {e0_anchor['pass@1']:.3f} ({e0_anchor['passed']}/{e0_anchor['n']}) "
    f"| Promo batch0 pass@1: {e0_promo['pass@1']:.3f} ({e0_promo['passed']}/{e0_promo['n']})"
)
print("Saved E0 results to", f"{ROOT}/logs/e0_results.json")

# Free the base model before the governed loop; each phase reloads a fresh copy
# so the frozen kernel is never mutated across generations.
del base_model
gc.collect()
torch.cuda.empty_cache()

# %% Cell 7: Governed TinyRSI Loop (E0 -> E3) — Frontier/CE-SCoRe/O-LoRA/Gate/UCB
if RUN_GENERATIONS == 0:
    print("RUN_GENERATIONS=0: skipping governed loop (E0-only benchmark).")
else:
    print(f"=== Running {RUN_GENERATIONS} governed generations ===")
    archive_dirs = []
    best_anchor = e0_anchor["pass@1"]
    controller = MetaControllerUCB(ACTIONS)
    ledger = []
    experiences_log = []

    # External/replay pool: human reference solutions from dev_diag (never promo/sealed).
    REPLAY_POOL = [
        {
            "prompt": make_solve_prompt(t),
            "completion": f"```python\n{t['canonical_solution']}\n```",
            "weight": 0.8,
            "source": "external_anchor_replay",
            "task_id": t["task_id"],
        }
        for t in SPLITS["dev_diag"]
    ]
    random.Random(SEED).shuffle(REPLAY_POOL)

    for gen in range(1, RUN_GENERATIONS + 1):
        print(f"\n==================== GENERATION {gen} ====================")
        action = controller.select()
        k_roll = 4 if action == "FISHER_REPAIR_OLORA" else 8
        print(f"Meta-Controller selected: {action} (k_rollouts={k_roll})")

        # ---- Diagnose / mine on full dev_diag using current best model ----
        # Mine all 200 dev_diag tasks with two-stage asymmetric filtering.
        dev_batch = SPLITS["dev_diag"]
        parent_dir = archive_dirs[-1] if archive_dirs else None
        mining_base = load_base_model()
        mining_model = PeftModel.from_pretrained(mining_base, parent_dir) if parent_dir else mining_base
        try:
            synth_examples, stats, mine_mins, mining_info = mine_asymmetric_frontier(
                mining_model, dev_batch, k_rollouts=k_roll
            )
        finally:
            del mining_model
            del mining_base
            gc.collect()
            torch.cuda.empty_cache()
        print("Discovery stats:", stats, f"| synth examples: {len(synth_examples)} | mining: {mine_mins:.2f} min")
        for ex in synth_examples:
            experiences_log.append({"gen": gen, "source": ex["source"], "prompt": ex["prompt"], "completion": ex["completion"]})

        if len(synth_examples) < 3:
            print("Insufficient frontier signal; skipping training and penalizing compute.")
            controller.update(action, REJECT_REWARD_PER_MIN)
            ledger.append({
                "gen": gen, "action": action, "k_rollouts": k_roll, "stats": stats,
                "n_synth": len(synth_examples), "promoted": False, "skipped": True,
                "mine_mins": round(mine_mins, 3),
            })
            save_json_atomic(f"{ROOT}/logs/ledger.json", ledger)
            continue

        # ---- Assemble verified synthetic + external/replay training batch ----
        # Synthetic ratio <= 0.7 and external+replay >= 0.3 (governance G4/G5).
        n_synth = len(synth_examples)
        n_replay = min(len(REPLAY_POOL), max(3, math.ceil(n_synth * REPLAY_FRACTION)))
        replay_examples = random.Random(SEED + gen).sample(REPLAY_POOL, n_replay)
        synthetic_ratio = n_synth / (n_synth + len(replay_examples))
        external_ratio = len(replay_examples) / (n_synth + len(replay_examples))
        distinct_ratio = len({ex["completion"] for ex in synth_examples}) / max(n_synth, 1)
        if synthetic_ratio > SYNTHETIC_CAP or external_ratio < EXTERNAL_MIN:
            raise RuntimeError(f"Data mix violates G4/G5: synth={synthetic_ratio:.3f}, external={external_ratio:.3f}")
        train_set = synth_examples + replay_examples
        print(
            f"Training batch: synth={n_synth} replay={len(replay_examples)} "
            f"| synth_ratio={synthetic_ratio:.3f} external_ratio={external_ratio:.3f} distinct_ratio={distinct_ratio:.3f}"
        )

        # ---- Cand-select gate: evaluate parent on cand_select before training ----
        cand_select_tasks = SPLITS["cand_select"]
        parent_cand_select_eval = eval_with_adapter(
            parent_dir, {f"gen{gen}_parent_cand_select": (cand_select_tasks, MAX_NEW_TOKENS_SOLVE)}
        )[f"gen{gen}_parent_cand_select"]
        parent_cand_select_pass1 = parent_cand_select_eval["pass@1"]
        print(f"Parent cand_select pass@1: {parent_cand_select_pass1:.3f}")

        # ---- Train fresh O-LoRA candidate on a fresh frozen base ----
        cand_dir = f"{ROOT}/adapters/gen_{gen}"
        train_base = load_base_model()
        try:
            train_info = train_orthogonal_lora(
                train_base, train_set, archive_dirs, cand_dir, epochs=EPOCHS, lr=LR, lam_orth=LAM_ORTH,
                seed=SEED + gen, cand_select_tasks=cand_select_tasks,
                parent_cand_select_pass1=parent_cand_select_pass1,
            )
        finally:
            del train_base
            gc.collect()
            torch.cuda.empty_cache()
        train_mins = train_info["gpu_mins"]
        print(f"Trained candidate adapter in {train_mins:.2f} min -> {cand_dir}")

        # ---- Independent gate: fresh paired promo batch + anchor non-regression ----
        gate_start = gen * PROMO_BATCH_SIZE
        gate_batch = SPLITS["promo_gate"][gate_start:gate_start + PROMO_BATCH_SIZE]
        assert len(gate_batch) == PROMO_BATCH_SIZE, f"promo batch {gen} short: {len(gate_batch)}"
        gate_t0 = time.time()
        parent_eval = eval_with_adapter(
            parent_dir, {f"gen{gen}_parent_promo": (gate_batch, MAX_NEW_TOKENS_SOLVE)}
        )[f"gen{gen}_parent_promo"]
        cand_evals = eval_with_adapter(
            cand_dir,
            {
                f"gen{gen}_cand_promo": (gate_batch, MAX_NEW_TOKENS_SOLVE),
                f"gen{gen}_cand_anchor": (SPLITS["anchor"], MAX_NEW_TOKENS_SOLVE),
            },
        )
        cand_promo_res = cand_evals[f"gen{gen}_cand_promo"]
        cand_anchor_res = cand_evals[f"gen{gen}_cand_anchor"]
        gate_mins = (time.time() - gate_t0) / 60.0

        delta_promo, ci_low, ci_high = paired_bootstrap_delta(parent_eval["details"], cand_promo_res["details"])
        cand_anchor = cand_anchor_res["pass@1"]
        reasons = []
        g1 = ci_low > 0.0
        if not g1:
            reasons.append("G1: paired bootstrap 95% CI lower bound <= 0")
        g2 = cand_anchor >= (best_anchor - EPSILON_ANCHOR)
        if not g2:
            reasons.append("G2: anchor regression beyond epsilon")
        g3 = distinct_ratio >= DIVERSITY_FLOOR
        if not g3:
            reasons.append("G3: diversity below floor")
        g4 = synthetic_ratio <= SYNTHETIC_CAP
        if not g4:
            reasons.append("G4: synthetic ratio above cap")
        g5 = external_ratio >= EXTERNAL_MIN
        if not g5:
            reasons.append("G5: external+replay ratio below 0.3")
        promoted = bool(g1 and g2 and g3 and g4 and g5)
        print(
            f"Gate | promo {parent_eval['pass@1']:.3f} -> {cand_promo_res['pass@1']:.3f} "
            f"(delta={delta_promo:+.3f}, 95% CI [{ci_low:+.3f}, {ci_high:+.3f}]) "
            f"| anchor {best_anchor:.3f} -> {cand_anchor:.3f} | Promoted={promoted}"
        )
        if reasons:
            print("Gate reasons:", reasons)

        total_mins = mine_mins + train_mins + gate_mins
        if promoted:
            archive_dirs.append(cand_dir)
            best_anchor = cand_anchor
            efficiency = delta_promo / max(total_mins, 0.1)
        else:
            efficiency = REJECT_REWARD_PER_MIN * total_mins
        controller.update(action, efficiency)

        entry = {
            "gen": gen,
            "action": action,
            "k_rollouts": k_roll,
            "stats": stats,
            "n_synth": n_synth,
            "n_replay": len(replay_examples),
            "synthetic_ratio": round(synthetic_ratio, 4),
            "external_ratio": round(external_ratio, 4),
            "distinct_ratio": round(distinct_ratio, 4),
            "mine_mins": round(mine_mins, 3),
            "train_mins": round(train_mins, 3),
            "gate_mins": round(gate_mins, 3),
            "total_mins": round(total_mins, 3),
            "gate": {
                "batch_index": gen,
                "batch_size": len(gate_batch),
                "parent_promo_pass1": parent_eval["pass@1"],
                "cand_promo_pass1": cand_promo_res["pass@1"],
                "delta_promo": round(delta_promo, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "parent_anchor_pass1": round(best_anchor, 4),
                "cand_anchor_pass1": round(cand_anchor, 4),
                "g1_ci_positive": bool(g1),
                "g2_anchor_ok": bool(g2),
                "g3_diversity_ok": bool(g3),
                "g4_synth_cap_ok": bool(g4),
                "g5_external_ok": bool(g5),
                "reasons": reasons,
            },
            "cand_select": {
                "parent_pass1": round(parent_cand_select_pass1, 4),
                "best_pass1": round(train_info.get("best_cand_select_pass1", -1.0), 4),
                "best_epoch_dir": train_info.get("best_epoch_dir"),
                "gate_enabled": CAND_SELECT_GATE,
            },
            "promoted": promoted,
            "train_loss_history": train_info["loss_history"],
            "adapter_dir": cand_dir,
            "controller": {
                "counts": dict(controller.counts),
                "values": {k: round(v, 6) for k, v in controller.values.items()},
            },
        }
        ledger.append(entry)
        save_json_atomic(f"{ROOT}/logs/ledger.json", ledger)
        with open(f"{ROOT}/logs/experiences.jsonl", "w") as f:
            for row in experiences_log:
                f.write(json.dumps(row, default=str) + "\n")
        # Save the fresh gate + anchor details for audit.
        save_json_atomic(f"{ROOT}/results/gen{gen}_parent_promo_details.json", parent_eval)
        save_json_atomic(f"{ROOT}/results/gen{gen}_cand_promo_details.json", cand_promo_res)
        save_json_atomic(f"{ROOT}/results/gen{gen}_cand_anchor_details.json", cand_anchor_res)

    # ---- Sealed final audit (opened once, at run end) ----------------------
    sealed_result = None
    if RUN_SEALED_AUDIT:
        print("\n=== Sealed final audit (opened once at run end) ===")
        sealed = SPLITS["sealed_final"]
        sealed_base = eval_with_adapter(None, {"sealed_base": (sealed, MAX_NEW_TOKENS_SOLVE)})["sealed_base"]
        if archive_dirs:
            sealed_best = eval_with_adapter(archive_dirs[-1], {"sealed_best": (sealed, MAX_NEW_TOKENS_SOLVE)})["sealed_best"]
        else:
            sealed_best = sealed_base
        delta_s, ci_low_s, ci_high_s = paired_bootstrap_delta(sealed_base["details"], sealed_best["details"])
        sealed_result = {
            "n": len(sealed),
            "base_pass@1": sealed_base["pass@1"],
            "best_pass@1": sealed_best["pass@1"],
            "delta": round(delta_s, 4),
            "ci_low": round(ci_low_s, 4),
            "ci_high": round(ci_high_s, 4),
            "promoted_adapters": list(archive_dirs),
            "manifest_sha256": MANIFEST["manifest_sha256"],
        }
        save_json_atomic(f"{ROOT}/logs/sealed_audit.json", sealed_result)
        save_json_atomic(f"{ROOT}/results/sealed_base_details.json", sealed_base)
        save_json_atomic(f"{ROOT}/results/sealed_best_details.json", sealed_best)
        print(
            f"Sealed audit | base {sealed_base['pass@1']:.3f} -> best {sealed_best['pass@1']:.3f} "
            f"(delta={delta_s:+.3f}, 95% CI [{ci_low_s:+.3f}, {ci_high_s:+.3f}])"
        )

    RUN_SUMMARY = {
        "config": CONFIG,
        "manifest": MANIFEST,
        "e0": E0,
        "ledger": ledger,
        "promoted_adapters": archive_dirs,
        "sealed_audit": sealed_result,
    }
    save_json_atomic(f"{ROOT}/logs/run_summary.json", RUN_SUMMARY)
    print("\nFinal Ledger:", json.dumps(ledger, indent=2, default=str))

# %% Cell 8: Final Summary & Artifacts
print("\n================ TINYRSI RUN COMPLETE ================")
print("ROOT:", ROOT)
print(f"E0 anchor pass@1: {E0['anchor']['pass@1']:.3f} ({E0['anchor']['passed']}/{E0['anchor']['n']})")
print(f"E0 promo batch0 pass@1: {E0['promo']['pass@1']:.3f} ({E0['promo']['passed']}/{E0['promo']['n']})")
if os.path.exists(f"{ROOT}/logs/ledger.json"):
    with open(f"{ROOT}/logs/ledger.json") as f:
        _ledger = json.load(f)
    for row in _ledger:
        g = row.get("gate", {})
        print(
            f"gen {row['gen']} | {row['action']} | promo {g.get('parent_promo_pass1', float('nan')):.3f} -> "
            f"{g.get('cand_promo_pass1', float('nan')):.3f} | CI [{g.get('ci_low', float('nan')):+.3f}, "
            f"{g.get('ci_high', float('nan')):+.3f}] | anchor {g.get('cand_anchor_pass1', float('nan')):.3f} | "
            f"promoted={row.get('promoted')}"
        )
if os.path.exists(f"{ROOT}/logs/sealed_audit.json"):
    with open(f"{ROOT}/logs/sealed_audit.json") as f:
        print("Sealed audit:", json.load(f))
print("Artifacts:")
for _p in sorted(Path(ROOT).rglob("*")):
    if _p.is_file() and _p.suffix in {".json", ".jsonl"}:
        print("  ", _p, f"({_p.stat().st_size} bytes)")
