# TinyRSI v0 — Kaggle Bootstrap (E0 -> E3)
# =============================================================================
# Run on Kaggle: Accelerator = GPU T4 x2 (or P100), Internet = On.
# Run cells in order. Each cell is delimited by "# %% Cell" banners.
# Domain: Algorithmic Python Synthesis & Repair (EvalPlus mbppplus+humanevalplus, 4-tier splits).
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

    evalplus is pinned to 0.2.1: evalplus 0.3.1 backtracks to 0.2.1 on the
    Kaggle Python 3.13 image due to transitive dependency conflicts. evalplus
    0.2.1 ships MBPP+ 399 tasks + HumanEval+ 164 tasks = 563 tasks total.
    """
    pkgs = [
        "transformers>=4.51.0,<5",
        "peft>=0.14.0,<1",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "safetensors>=0.4.0",
        "evalplus==0.2.1",  # pinned (0.3.1 backtracks); 399 MBPP+ + 164 HumanEval+ = 563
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
import ast
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
try:
    from importlib.metadata import version as _pkg_version
    _proto_v = _pkg_version("protobuf")
    try:
        _ep_v = _pkg_version("evalplus")
    except Exception:
        _ep_v = "unknown"
    print("evalplus:", _ep_v, "| protobuf:", _proto_v)  # EvalPlus 0.2.1 pinned; 563 tasks
except Exception as _e:
    print("Package version probe skipped:", _e)

# ---- Pinned v0 config (mirrors configs/base.yaml) -------------------------
ROOT = "/kaggle/working/tinyrsi_v0"
RUN_GENERATIONS = 2          # Phase 1.5b: two high-signal gens -> promo batches 85/85 (1-gen verification -> 170)
RUN_CANONICAL_SELF_TEST = True  # smoke verifies the oracle; full runs may set False (pinned manifest hash still enforced)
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
MAX_NEW_TOKENS_REPAIR = 768       # Stage C: concise non-thinking repair (no 2048-token think truncation)
BATCH_SIZE = 8
TEMPERATURE_SOLVE = 0.7
TEMPERATURE_REPAIR = 0.4          # Stage C: concise non-thinking repair
TEMPERATURE_GREEDY = 0.0
TOP_P = 0.95
MAX_SEQ_LEN = 1536

# Splits (evalplus 0.2.1: mbppplus 399 + humanevalplus 164 = 563 disjoint tasks)
DEV_DIAG_SIZE = 200      # mining pool (re-mined across generations)
CAND_SELECT_SIZE = 60    # 40 select + 20 retention (never touches promo_gate)
CAND_SELECT_RETAIN_SIZE = 20  # retention slice used to score epoch checkpoints
ANCHOR_SIZE = 30         # non-regression anchor
PROMO_GATE_SIZE = 170    # blind promotion gate (partitioned into max(1, run_generations) batches)
SEALED_FINAL_SIZE = 103  # locked final audit (remainder: 563 - 460)

# Training (O-LoRA) — Phase 1.5b: tame drift on small (~50-70) synthetic sets
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EPOCHS = 3               # cosine LR: 3 epochs, select best on net select-minus-retention-drop score
LR = 5e-5
WEIGHT_DECAY = 0.1
LAM_ORTH = 0.05          # penalty vs prior promoted adapters (0 in gen 1 with empty archive)
LAM_BASE = 0.01          # base-anchor L2 penalty on ||B @ A||_F^2 (bounds drift from theta_0)
# DPO + KL-Replay cached Arm A hyperparameters (see docs/breakthroughs.md §15)
LR_DPO = 2e-5            # lower LR for DPO to preserve anchor
LAM_BASE_DPO = 0.05      # stronger base-anchor penalty (0.01 let drift climb 0.09→0.35→0.41)
DPO_BETA = 0.1           # DPO temperature: amplifies logical delta between y+ and y-
LAM_NLL = 0.05           # light NLL on y+ to prevent DPO likelihood displacement
LAM_KL = 0.25            # token-level KL on replay to lock base anchor distribution
TOP_K_KL = 64            # top-K reference probs for low-VRAM KL approximation
GRAD_ACCUM = 4
REPLAY_FRACTION = 0.45   # canonical human external replay per synthetic example
ON_POLICY_REPLAY_TARGET = 40  # Stage A verified greedy solutions (own token distribution)
TARGET_TRAIN_EXAMPLES = 70   # accumulate frontier+repaired synthetic before training

# Asymmetric thinking (Phase 1.5): mining/repair uses thinking=True; eval stays greedy
ENABLE_THINKING_MINING = True
ENABLE_THINKING_EVAL = False
MAX_NEW_TOKENS_THINK = 2048
THINK_BATCH_SIZE = 4
# Option B truncation rescue: when a thinking rollout exhausts the token budget
# before emitting </think>, append a budget-forcing suffix and sample one short
# continuation (mining only; eval splits/gates are untouched).
THINK_CONTINUATION_SUFFIX = "\n\nWait, I have enough analysis. Let me write the final solution now.\n</think>\n\n```python\n"
THINK_CONTINUATION_MAX_NEW_TOKENS = 512
THINK_CONTINUATION_TEMPERATURE = 0.2

# Promotion gate (docs/governance.md G1-G5)
EPSILON_ANCHOR = 0.04
SYNTHETIC_CAP = 0.7
EXTERNAL_MIN = 0.3
DIVERSITY_FLOOR = 0.0
BOOTSTRAP_RESAMPLES = 10000

# Controller (Phase 1.5b: k=4 only; k=8 proved slower and worse on anchor/promo)
UCB_C = 0.5
ACTIONS = ["FISHER_REPAIR_OLORA"]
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
    "run_canonical_self_test": RUN_CANONICAL_SELF_TEST,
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
    "weight_decay": WEIGHT_DECAY,
    "lam_orth": LAM_ORTH,
    "lam_base": LAM_BASE,
    "grad_accum": GRAD_ACCUM,
    "replay_fraction": REPLAY_FRACTION,
    "on_policy_replay_target": ON_POLICY_REPLAY_TARGET,
    "cand_select_retain_size": CAND_SELECT_RETAIN_SIZE,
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
    "think_continuation_max_new_tokens": THINK_CONTINUATION_MAX_NEW_TOKENS,
    "think_continuation_temperature": THINK_CONTINUATION_TEMPERATURE,
    "target_train_examples": TARGET_TRAIN_EXAMPLES,
    "cand_select_gate": CAND_SELECT_GATE,
}
with open(f"{ROOT}/run_config.json", "w") as _f:
    json.dump(CONFIG, _f, indent=2, default=str)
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


def _json_pack(o):
    """Recursively encode values JSON cannot natively round-trip.

    EvalPlus mbpp_deserialize_inputs produces tuples, sets, and complex numbers
    (e.g. Mbpp/124, 252, 580, 720). Plain json.dumps silently turns tuples into
    lists, and the former default=str fallback turned complex into strings.
    Tagged wrappers survive save_json_atomic/load_json_file and oracle payloads.
    """
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    if isinstance(o, complex):
        return {"__complex__": [o.real, o.imag]}
    if isinstance(o, tuple):
        return {"__tuple__": [_json_pack(x) for x in o]}
    if isinstance(o, (set, frozenset)):
        return {"__set__": [_json_pack(x) for x in o]}
    if isinstance(o, bytes):
        return {"__bytes__": list(o)}
    if isinstance(o, list):
        return [_json_pack(x) for x in o]
    if isinstance(o, dict):
        return {k: _json_pack(v) for k, v in o.items()}
    try:
        import numpy as _np
        if isinstance(o, _np.generic):
            return _json_pack(o.item())
        if isinstance(o, _np.ndarray):
            return _json_pack(o.tolist())
    except Exception:
        pass
    raise TypeError(f"Object of type {type(o).__name__} is not JSON packable")


def json_object_hook(d):
    """Rebuild tagged values produced by _json_pack (bottom-up)."""
    if len(d) == 1:
        if "__complex__" in d:
            re_, im_ = d["__complex__"]
            return complex(re_, im_)
        if "__tuple__" in d:
            return tuple(d["__tuple__"])
        if "__set__" in d:
            return set(d["__set__"])
        if "__bytes__" in d:
            return bytes(d["__bytes__"])
    return d


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_pack(obj), f, indent=2)
    os.replace(tmp, path)


def load_json_file(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f, object_hook=json_object_hook)


def _promo_batch_sizes(total, n_batches):
    base, rem = divmod(total, n_batches)
    return [base + (1 if i < rem else 0) for i in range(n_batches)]


EXPECTED_MANIFEST_SHA256 = "4222cf4430b8870194ffcfb8d023e46f797c7629e7e6e2cb9c2a27f75b3256b4"

# Measured canonical runtime (seconds) for all 563 EvalPlus 0.2.1 tasks on
# Kaggle CPU, captured by the clean v10 canonical self-test. Embedded so
# RUN_CANONICAL_SELF_TEST=False still gets per-task oracle timeouts.
REF_TIME_S_BY_TASK = {
    'HumanEval/0': 0.061,
    'HumanEval/1': 0.0683,
    'HumanEval/10': 0.0662,
    'HumanEval/100': 0.1456,
    'HumanEval/101': 0.0568,
    'HumanEval/102': 0.055,
    'HumanEval/103': 0.0552,
    'HumanEval/104': 0.0821,
    'HumanEval/105': 0.0641,
    'HumanEval/106': 0.058,
    'HumanEval/107': 0.0684,
    'HumanEval/108': 0.0836,
    'HumanEval/109': 0.061,
    'HumanEval/11': 0.0579,
    'HumanEval/110': 0.0643,
    'HumanEval/111': 0.0582,
    'HumanEval/112': 0.0568,
    'HumanEval/113': 0.0714,
    'HumanEval/114': 0.0644,
    'HumanEval/115': 0.0671,
    'HumanEval/116': 0.1053,
    'HumanEval/117': 0.0592,
    'HumanEval/118': 0.0573,
    'HumanEval/119': 0.0579,
    'HumanEval/12': 0.0601,
    'HumanEval/120': 0.0624,
    'HumanEval/121': 0.0604,
    'HumanEval/122': 0.0659,
    'HumanEval/123': 0.0565,
    'HumanEval/124': 0.0558,
    'HumanEval/125': 0.0563,
    'HumanEval/126': 0.0632,
    'HumanEval/127': 0.0759,
    'HumanEval/128': 0.0619,
    'HumanEval/129': 0.0558,
    'HumanEval/13': 0.0565,
    'HumanEval/130': 1.918,
    'HumanEval/131': 0.054,
    'HumanEval/132': 0.0723,
    'HumanEval/133': 0.0639,
    'HumanEval/134': 0.0558,
    'HumanEval/135': 0.074,
    'HumanEval/136': 0.066,
    'HumanEval/137': 0.0571,
    'HumanEval/138': 0.0536,
    'HumanEval/139': 4.9025,
    'HumanEval/14': 0.0612,
    'HumanEval/140': 0.0594,
    'HumanEval/141': 0.0614,
    'HumanEval/142': 0.0708,
    'HumanEval/143': 0.0598,
    'HumanEval/144': 0.0563,
    'HumanEval/145': 0.0776,
    'HumanEval/146': 0.0622,
    'HumanEval/147': 0.0535,
    'HumanEval/148': 0.0573,
    'HumanEval/149': 0.0614,
    'HumanEval/15': 2.7663,
    'HumanEval/150': 0.0575,
    'HumanEval/151': 0.0804,
    'HumanEval/152': 0.0638,
    'HumanEval/153': 0.054,
    'HumanEval/154': 0.0638,
    'HumanEval/155': 0.0529,
    'HumanEval/156': 0.0575,
    'HumanEval/157': 0.0554,
    'HumanEval/158': 0.061,
    'HumanEval/159': 0.0545,
    'HumanEval/16': 0.0551,
    'HumanEval/160': 0.0611,
    'HumanEval/161': 0.0585,
    'HumanEval/162': 0.057,
    'HumanEval/163': 0.0551,
    'HumanEval/17': 0.0553,
    'HumanEval/18': 0.0566,
    'HumanEval/19': 0.0531,
    'HumanEval/2': 0.0564,
    'HumanEval/20': 0.0662,
    'HumanEval/21': 0.0646,
    'HumanEval/22': 0.0749,
    'HumanEval/23': 0.0558,
    'HumanEval/24': 0.1194,
    'HumanEval/25': 0.2077,
    'HumanEval/26': 0.0647,
    'HumanEval/27': 0.0612,
    'HumanEval/28': 0.0623,
    'HumanEval/29': 0.0588,
    'HumanEval/3': 0.063,
    'HumanEval/30': 0.0628,
    'HumanEval/31': 0.1177,
    'HumanEval/32': 0.2118,
    'HumanEval/33': 0.0656,
    'HumanEval/34': 0.0619,
    'HumanEval/35': 0.0646,
    'HumanEval/36': 1.8445,
    'HumanEval/37': 0.0615,
    'HumanEval/38': 0.0679,
    'HumanEval/39': 0.0542,
    'HumanEval/4': 0.0616,
    'HumanEval/40': 0.0878,
    'HumanEval/41': 0.0519,
    'HumanEval/42': 0.0616,
    'HumanEval/43': 0.0735,
    'HumanEval/44': 0.0541,
    'HumanEval/45': 0.066,
    'HumanEval/46': 0.0554,
    'HumanEval/47': 0.0645,
    'HumanEval/48': 0.0552,
    'HumanEval/49': 0.0588,
    'HumanEval/5': 0.0536,
    'HumanEval/50': 0.0637,
    'HumanEval/51': 0.0576,
    'HumanEval/52': 0.0549,
    'HumanEval/53': 0.056,
    'HumanEval/54': 0.0594,
    'HumanEval/55': 0.0527,
    'HumanEval/56': 0.056,
    'HumanEval/57': 0.0618,
    'HumanEval/58': 0.0651,
    'HumanEval/59': 2.4305,
    'HumanEval/6': 0.053,
    'HumanEval/60': 0.0527,
    'HumanEval/61': 0.0596,
    'HumanEval/62': 0.0641,
    'HumanEval/63': 0.0525,
    'HumanEval/64': 0.0586,
    'HumanEval/65': 0.0556,
    'HumanEval/66': 0.0636,
    'HumanEval/67': 0.0545,
    'HumanEval/68': 0.0638,
    'HumanEval/69': 0.0754,
    'HumanEval/7': 0.0569,
    'HumanEval/70': 0.0598,
    'HumanEval/71': 0.0571,
    'HumanEval/72': 0.0587,
    'HumanEval/73': 0.0758,
    'HumanEval/74': 0.0642,
    'HumanEval/75': 0.0532,
    'HumanEval/76': 0.0547,
    'HumanEval/77': 0.0527,
    'HumanEval/78': 0.0625,
    'HumanEval/79': 0.0523,
    'HumanEval/8': 0.0625,
    'HumanEval/80': 0.0579,
    'HumanEval/81': 0.0694,
    'HumanEval/82': 0.0554,
    'HumanEval/83': 1.5735,
    'HumanEval/84': 0.0631,
    'HumanEval/85': 0.0615,
    'HumanEval/86': 0.0636,
    'HumanEval/87': 0.0553,
    'HumanEval/88': 0.0614,
    'HumanEval/89': 0.0641,
    'HumanEval/9': 0.066,
    'HumanEval/90': 0.0589,
    'HumanEval/91': 0.0568,
    'HumanEval/92': 0.058,
    'HumanEval/93': 0.0845,
    'HumanEval/94': 1.8296,
    'HumanEval/95': 0.0578,
    'HumanEval/96': 0.1043,
    'HumanEval/97': 0.0559,
    'HumanEval/98': 0.0594,
    'HumanEval/99': 0.0553,
    'Mbpp/100': 0.0668,
    'Mbpp/101': 0.0527,
    'Mbpp/102': 0.0536,
    'Mbpp/103': 0.0522,
    'Mbpp/104': 0.0536,
    'Mbpp/105': 0.054,
    'Mbpp/106': 0.0539,
    'Mbpp/108': 0.0534,
    'Mbpp/109': 0.0526,
    'Mbpp/11': 0.0522,
    'Mbpp/111': 0.0569,
    'Mbpp/113': 0.0531,
    'Mbpp/115': 0.0531,
    'Mbpp/116': 0.0525,
    'Mbpp/117': 0.0557,
    'Mbpp/118': 0.0525,
    'Mbpp/119': 0.0519,
    'Mbpp/12': 0.0566,
    'Mbpp/120': 0.0544,
    'Mbpp/123': 3.4051,
    'Mbpp/124': 0.0538,
    'Mbpp/125': 0.053,
    'Mbpp/126': 0.062,
    'Mbpp/127': 0.0518,
    'Mbpp/128': 0.0522,
    'Mbpp/129': 0.0545,
    'Mbpp/130': 0.0558,
    'Mbpp/131': 0.0564,
    'Mbpp/132': 0.0543,
    'Mbpp/133': 0.0525,
    'Mbpp/135': 0.0539,
    'Mbpp/137': 0.0534,
    'Mbpp/138': 0.0515,
    'Mbpp/139': 0.0514,
    'Mbpp/14': 0.0516,
    'Mbpp/140': 0.0549,
    'Mbpp/141': 0.0555,
    'Mbpp/142': 0.0536,
    'Mbpp/143': 0.0581,
    'Mbpp/145': 0.0524,
    'Mbpp/16': 0.0526,
    'Mbpp/160': 0.0558,
    'Mbpp/161': 0.0545,
    'Mbpp/162': 0.5934,
    'Mbpp/164': 0.0523,
    'Mbpp/165': 0.055,
    'Mbpp/166': 0.0588,
    'Mbpp/167': 0.0532,
    'Mbpp/168': 0.0532,
    'Mbpp/17': 0.0547,
    'Mbpp/170': 0.0547,
    'Mbpp/171': 0.052,
    'Mbpp/172': 0.0536,
    'Mbpp/18': 0.0513,
    'Mbpp/19': 0.0572,
    'Mbpp/2': 0.0537,
    'Mbpp/20': 0.0523,
    'Mbpp/222': 0.0544,
    'Mbpp/223': 0.054,
    'Mbpp/224': 0.0546,
    'Mbpp/226': 0.0531,
    'Mbpp/227': 0.054,
    'Mbpp/229': 0.0528,
    'Mbpp/230': 0.0529,
    'Mbpp/232': 0.0528,
    'Mbpp/233': 0.052,
    'Mbpp/234': 0.052,
    'Mbpp/235': 0.0521,
    'Mbpp/237': 0.055,
    'Mbpp/238': 0.0537,
    'Mbpp/239': 0.1361,
    'Mbpp/240': 0.0534,
    'Mbpp/242': 0.0525,
    'Mbpp/244': 0.0524,
    'Mbpp/245': 0.0557,
    'Mbpp/247': 0.1386,
    'Mbpp/249': 0.0527,
    'Mbpp/250': 0.054,
    'Mbpp/251': 0.0552,
    'Mbpp/252': 0.0529,
    'Mbpp/253': 0.0566,
    'Mbpp/255': 2.9579,
    'Mbpp/256': 0.2099,
    'Mbpp/257': 0.0535,
    'Mbpp/259': 0.056,
    'Mbpp/260': 0.0609,
    'Mbpp/261': 0.052,
    'Mbpp/262': 0.0652,
    'Mbpp/264': 0.0527,
    'Mbpp/265': 0.054,
    'Mbpp/266': 0.0522,
    'Mbpp/267': 0.0522,
    'Mbpp/268': 0.0526,
    'Mbpp/269': 0.0535,
    'Mbpp/270': 0.0537,
    'Mbpp/271': 4.4622,
    'Mbpp/272': 0.0582,
    'Mbpp/273': 0.0544,
    'Mbpp/274': 0.0533,
    'Mbpp/276': 0.0547,
    'Mbpp/277': 0.0533,
    'Mbpp/278': 0.0663,
    'Mbpp/279': 0.0525,
    'Mbpp/280': 0.0543,
    'Mbpp/281': 0.0525,
    'Mbpp/282': 0.0533,
    'Mbpp/283': 0.0529,
    'Mbpp/284': 0.0535,
    'Mbpp/285': 0.0524,
    'Mbpp/286': 0.0536,
    'Mbpp/287': 0.054,
    'Mbpp/290': 0.0551,
    'Mbpp/292': 0.0528,
    'Mbpp/293': 0.0527,
    'Mbpp/294': 0.0574,
    'Mbpp/295': 0.0539,
    'Mbpp/296': 0.0538,
    'Mbpp/297': 0.0564,
    'Mbpp/299': 0.0541,
    'Mbpp/3': 0.0535,
    'Mbpp/300': 1.6615,
    'Mbpp/301': 0.1043,
    'Mbpp/305': 0.0539,
    'Mbpp/306': 0.0534,
    'Mbpp/308': 0.0537,
    'Mbpp/309': 0.0516,
    'Mbpp/310': 0.0528,
    'Mbpp/311': 0.0529,
    'Mbpp/312': 0.052,
    'Mbpp/388': 0.0528,
    'Mbpp/389': 2.0094,
    'Mbpp/390': 0.0553,
    'Mbpp/391': 0.0527,
    'Mbpp/392': 4.411,
    'Mbpp/394': 0.0652,
    'Mbpp/395': 0.0543,
    'Mbpp/396': 0.0548,
    'Mbpp/397': 0.0531,
    'Mbpp/398': 0.0554,
    'Mbpp/4': 0.0531,
    'Mbpp/400': 0.0551,
    'Mbpp/404': 0.0521,
    'Mbpp/405': 0.0548,
    'Mbpp/406': 0.0521,
    'Mbpp/407': 0.0525,
    'Mbpp/409': 0.0546,
    'Mbpp/410': 0.0547,
    'Mbpp/412': 0.0537,
    'Mbpp/413': 0.0543,
    'Mbpp/414': 0.053,
    'Mbpp/415': 0.0551,
    'Mbpp/418': 0.0554,
    'Mbpp/419': 0.0523,
    'Mbpp/420': 0.0526,
    'Mbpp/421': 0.0532,
    'Mbpp/422': 0.0539,
    'Mbpp/424': 0.0534,
    'Mbpp/425': 0.0562,
    'Mbpp/426': 0.0535,
    'Mbpp/427': 0.0543,
    'Mbpp/428': 0.0544,
    'Mbpp/429': 0.0544,
    'Mbpp/430': 0.0518,
    'Mbpp/431': 0.054,
    'Mbpp/432': 0.0541,
    'Mbpp/433': 0.0541,
    'Mbpp/435': 0.0529,
    'Mbpp/436': 0.0526,
    'Mbpp/437': 0.0541,
    'Mbpp/438': 0.0561,
    'Mbpp/439': 0.0554,
    'Mbpp/440': 0.0514,
    'Mbpp/441': 0.0533,
    'Mbpp/442': 0.0539,
    'Mbpp/445': 0.0549,
    'Mbpp/446': 0.0556,
    'Mbpp/447': 0.0525,
    'Mbpp/448': 0.0547,
    'Mbpp/450': 0.0573,
    'Mbpp/451': 0.0532,
    'Mbpp/453': 0.5191,
    'Mbpp/454': 0.0517,
    'Mbpp/455': 0.0526,
    'Mbpp/456': 0.0531,
    'Mbpp/457': 0.055,
    'Mbpp/458': 0.0528,
    'Mbpp/459': 0.0542,
    'Mbpp/460': 0.0559,
    'Mbpp/461': 0.0526,
    'Mbpp/462': 0.0578,
    'Mbpp/463': 0.0532,
    'Mbpp/465': 0.0537,
    'Mbpp/468': 0.0538,
    'Mbpp/470': 0.0534,
    'Mbpp/471': 0.0524,
    'Mbpp/472': 0.0524,
    'Mbpp/473': 0.056,
    'Mbpp/474': 0.0522,
    'Mbpp/475': 0.054,
    'Mbpp/476': 0.052,
    'Mbpp/477': 0.0511,
    'Mbpp/478': 0.056,
    'Mbpp/479': 0.0526,
    'Mbpp/554': 0.0533,
    'Mbpp/555': 0.0528,
    'Mbpp/556': 0.0539,
    'Mbpp/557': 0.0529,
    'Mbpp/558': 0.0544,
    'Mbpp/559': 0.0581,
    'Mbpp/56': 0.0531,
    'Mbpp/560': 0.0523,
    'Mbpp/562': 0.0588,
    'Mbpp/563': 0.0518,
    'Mbpp/564': 0.0542,
    'Mbpp/565': 0.0536,
    'Mbpp/566': 0.0539,
    'Mbpp/567': 0.0533,
    'Mbpp/568': 0.0567,
    'Mbpp/569': 0.0534,
    'Mbpp/57': 0.0534,
    'Mbpp/572': 0.0544,
    'Mbpp/573': 0.0547,
    'Mbpp/574': 0.0515,
    'Mbpp/576': 0.0538,
    'Mbpp/577': 0.0541,
    'Mbpp/578': 0.0556,
    'Mbpp/579': 0.0553,
    'Mbpp/58': 0.0536,
    'Mbpp/580': 0.0566,
    'Mbpp/581': 0.054,
    'Mbpp/582': 0.0515,
    'Mbpp/583': 1.0914,
    'Mbpp/585': 0.0552,
    'Mbpp/586': 0.0644,
    'Mbpp/587': 0.0539,
    'Mbpp/588': 0.0545,
    'Mbpp/589': 1.8867,
    'Mbpp/59': 0.0543,
    'Mbpp/590': 0.0539,
    'Mbpp/591': 0.0546,
    'Mbpp/592': 2.9008,
    'Mbpp/593': 0.0522,
    'Mbpp/594': 0.0542,
    'Mbpp/595': 0.0541,
    'Mbpp/596': 0.0567,
    'Mbpp/597': 0.0534,
    'Mbpp/598': 0.0518,
    'Mbpp/599': 31.7472,
    'Mbpp/6': 0.0524,
    'Mbpp/600': 0.0527,
    'Mbpp/602': 0.0521,
    'Mbpp/603': 3.9156,
    'Mbpp/604': 0.0542,
    'Mbpp/605': 0.1374,
    'Mbpp/606': 0.052,
    'Mbpp/607': 0.0555,
    'Mbpp/608': 0.0842,
    'Mbpp/61': 0.054,
    'Mbpp/610': 0.0523,
    'Mbpp/611': 0.0537,
    'Mbpp/612': 0.0566,
    'Mbpp/614': 0.0542,
    'Mbpp/615': 0.0551,
    'Mbpp/616': 0.0576,
    'Mbpp/618': 0.0527,
    'Mbpp/619': 0.0524,
    'Mbpp/62': 0.0537,
    'Mbpp/620': 0.055,
    'Mbpp/622': 0.0553,
    'Mbpp/623': 0.0519,
    'Mbpp/624': 0.0542,
    'Mbpp/626': 0.053,
    'Mbpp/628': 0.0559,
    'Mbpp/629': 0.0536,
    'Mbpp/63': 0.0545,
    'Mbpp/630': 0.459,
    'Mbpp/631': 0.0551,
    'Mbpp/632': 0.0542,
    'Mbpp/633': 0.0546,
    'Mbpp/635': 0.0539,
    'Mbpp/637': 0.0523,
    'Mbpp/638': 0.0533,
    'Mbpp/639': 0.0527,
    'Mbpp/64': 0.0553,
    'Mbpp/640': 0.0521,
    'Mbpp/641': 0.0517,
    'Mbpp/643': 0.0606,
    'Mbpp/644': 0.0536,
    'Mbpp/65': 0.0604,
    'Mbpp/66': 0.0539,
    'Mbpp/67': 0.0792,
    'Mbpp/68': 0.0577,
    'Mbpp/69': 0.0546,
    'Mbpp/7': 0.0532,
    'Mbpp/70': 0.0535,
    'Mbpp/71': 0.0537,
    'Mbpp/72': 0.0528,
    'Mbpp/720': 0.0545,
    'Mbpp/721': 0.0559,
    'Mbpp/722': 0.0569,
    'Mbpp/723': 0.0544,
    'Mbpp/724': 0.0619,
    'Mbpp/725': 0.0523,
    'Mbpp/726': 0.0538,
    'Mbpp/728': 0.0563,
    'Mbpp/730': 0.0524,
    'Mbpp/731': 0.0534,
    'Mbpp/732': 0.0529,
    'Mbpp/733': 0.0519,
    'Mbpp/734': 0.0521,
    'Mbpp/735': 0.0529,
    'Mbpp/736': 0.0525,
    'Mbpp/737': 0.0527,
    'Mbpp/739': 0.0519,
    'Mbpp/74': 0.0529,
    'Mbpp/740': 0.0521,
    'Mbpp/741': 0.0517,
    'Mbpp/742': 0.0557,
    'Mbpp/743': 0.0523,
    'Mbpp/744': 0.0546,
    'Mbpp/745': 0.198,
    'Mbpp/746': 0.0536,
    'Mbpp/748': 0.0548,
    'Mbpp/749': 0.0557,
    'Mbpp/75': 0.0555,
    'Mbpp/750': 0.0547,
    'Mbpp/751': 0.0536,
    'Mbpp/752': 0.0548,
    'Mbpp/753': 0.0531,
    'Mbpp/754': 0.0541,
    'Mbpp/755': 0.0535,
    'Mbpp/757': 0.0646,
    'Mbpp/758': 0.0544,
    'Mbpp/759': 0.0542,
    'Mbpp/760': 0.0555,
    'Mbpp/762': 0.0536,
    'Mbpp/763': 0.0531,
    'Mbpp/764': 0.0529,
    'Mbpp/765': 0.0527,
    'Mbpp/766': 0.0531,
    'Mbpp/767': 0.0558,
    'Mbpp/769': 0.0531,
    'Mbpp/77': 0.0532,
    'Mbpp/770': 0.0662,
    'Mbpp/771': 0.0526,
    'Mbpp/772': 0.0537,
    'Mbpp/773': 0.0541,
    'Mbpp/775': 0.053,
    'Mbpp/777': 0.0625,
    'Mbpp/778': 0.0548,
    'Mbpp/780': 0.055,
    'Mbpp/781': 0.0671,
    'Mbpp/782': 0.0562,
    'Mbpp/783': 0.0543,
    'Mbpp/784': 0.0522,
    'Mbpp/785': 0.0532,
    'Mbpp/786': 0.055,
    'Mbpp/787': 0.0511,
    'Mbpp/788': 0.0527,
    'Mbpp/79': 0.0515,
    'Mbpp/790': 0.0547,
    'Mbpp/791': 0.0553,
    'Mbpp/792': 0.0602,
    'Mbpp/793': 0.0531,
    'Mbpp/794': 0.0557,
    'Mbpp/796': 0.0536,
    'Mbpp/797': 0.0529,
    'Mbpp/798': 0.0522,
    'Mbpp/799': 0.0532,
    'Mbpp/8': 0.055,
    'Mbpp/80': 0.0525,
    'Mbpp/800': 0.0519,
    'Mbpp/801': 0.0528,
    'Mbpp/803': 0.0514,
    'Mbpp/804': 0.0518,
    'Mbpp/805': 0.0594,
    'Mbpp/806': 0.0534,
    'Mbpp/807': 0.0528,
    'Mbpp/808': 0.0525,
    'Mbpp/809': 0.0537,
    'Mbpp/82': 0.0552,
    'Mbpp/83': 0.0521,
    'Mbpp/84': 1.842,
    'Mbpp/85': 0.0517,
    'Mbpp/86': 0.0524,
    'Mbpp/87': 0.0561,
    'Mbpp/88': 0.0532,
    'Mbpp/89': 0.0519,
    'Mbpp/9': 0.0566,
    'Mbpp/90': 0.0524,
    'Mbpp/91': 0.0521,
    'Mbpp/92': 0.052,
    'Mbpp/93': 0.0522,
    'Mbpp/94': 0.0553,
    'Mbpp/95': 0.0552,
    'Mbpp/96': 0.1587,
    'Mbpp/97': 0.06,
    'Mbpp/98': 0.052,
    'Mbpp/99': 0.0528,
}


def _as_input_list(value):
    """EvalPlus 0.2.1 ships Mbpp/793 with plus_input={} (malformed); official
    evaluation iterates it as zero inputs, so normalize non-lists to []."""
    return value if isinstance(value, list) else []


def reference_solution(task):
    """Full runnable reference source for a task.

    HumanEval+ stores only the indented function body in canonical_solution,
    while Mbpp+ stores the complete function. Self-test/replay targets need
    runnable code, so prepend the HumanEval+ prompt (imports + def + docstring).
    """
    if task["source"] == "humanevalplus":
        return task["prompt"] + "\n" + task["canonical_solution"]
    return task["canonical_solution"]


def _split_manifest(splits, seed):
    # E0 no longer consumes a promo batch (parent-vs-candidate gate comparison is
    # paired on the same batch), so all promo_n batches belong to generations.
    promo_n = max(1, RUN_GENERATIONS)
    return {
        "seed": seed,
        "dataset": "mbppplus+humanevalplus",
        "config": "evalplus",
        "counts": {k: len(v) for k, v in splits.items()},
        "promo_batches": promo_n,
        "promo_batch_sizes": _promo_batch_sizes(len(splits["promo_gate"]), promo_n),
        "promo_total": len(splits["promo_gate"]),
        "sealed_final_size": len(splits["sealed_final"]),
        "manifest_sha256": _manifest_hash(splits),
    }


def _apply_known_ref_times(splits):
    """Populate missing ref_time_s from the embedded v10 Kaggle timing table.

    Canonical self-test (when enabled) still measures fresh timings and overwrites
    these afterwards; full runs with RUN_CANONICAL_SELF_TEST=False keep the
    measured v10 values instead of falling back to the 300 s default timeout.
    """
    applied = 0
    for rows in splits.values():
        for task in rows:
            if task.get("ref_time_s") is None and task["task_id"] in REF_TIME_S_BY_TASK:
                task["ref_time_s"] = REF_TIME_S_BY_TASK[task["task_id"]]
                applied += 1
    return applied


def build_evalplus_splits(seed=SEED):
    """Build disjoint 4-tier + anchor splits from mbppplus + humanevalplus.

    Sizes: dev_diag=200, cand_select=60, anchor=30, promo_gate=170,
    sealed_final=remainder. evalplus 0.2.1 ships 399 mbppplus + 164 humanevalplus
    = 563 tasks, so sealed_final = 103. promo_gate is partitioned into
    max(1, run_generations) batches whose sizes differ by at most 1.
    """
    split_path = f"{ROOT}/splits/evalplus_4tier.json"
    if os.path.exists(split_path):
        splits = load_json_file(split_path)
        meta = _split_manifest(splits, seed)
        if meta["manifest_sha256"] == EXPECTED_MANIFEST_SHA256:
            _apply_known_ref_times(splits)
            save_json_atomic(f"{ROOT}/splits/manifest.json", meta)
            _check_disjoint(splits)
            return splits, meta
        print("Cached splits manifest mismatch (expected evalplus 0.2.1 563-task splits); rebuilding...")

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
                    "base_input": _as_input_list(row["base_input"]),
                    "plus_input": _as_input_list(row["plus_input"]),
                    "atol": row.get("atol", 0.0),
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
    _apply_known_ref_times(splits)
    meta = _split_manifest(splits, seed)
    assert meta["manifest_sha256"] == EXPECTED_MANIFEST_SHA256, (
        "EvalPlus split manifest mismatch: expected evalplus==0.2.1 563-task splits "
        f"({EXPECTED_MANIFEST_SHA256}), got {meta['manifest_sha256']}. "
        "Check evalplus version and dataset downloads."
    )
    os.makedirs(f"{ROOT}/splits", exist_ok=True)
    save_json_atomic(split_path, splits)
    save_json_atomic(f"{ROOT}/splits/manifest.json", meta)
    return splits, meta


SPLITS, MANIFEST = build_evalplus_splits()
PROMO_BATCH_SIZES = MANIFEST["promo_batch_sizes"]
print("Split counts:", MANIFEST["counts"])
print("Promo batches:", MANIFEST["promo_batches"], "x", PROMO_BATCH_SIZES, "| sealed_final:", MANIFEST["sealed_final_size"])
print("Manifest SHA256:", MANIFEST["manifest_sha256"])


def promo_batch_range(batch_idx):
    """(start, end) slice of the disjoint, exhaustive promo_gate partition."""
    start = sum(PROMO_BATCH_SIZES[:batch_idx])
    return start, start + PROMO_BATCH_SIZES[batch_idx]


# ---- Sandboxed deterministic differential oracle -----------------------------
# Untrusted candidate code runs in a fresh isolated Python subprocess with a
# hard timeout. We execute BOTH the canonical reference and the candidate
# against base + plus inputs and require exact (or atol) agreement.
_ORACLE_WORKER = r"""
import contextlib, copy, json, math, sys

def _decode_hook(d):
    if len(d) == 1:
        if "__complex__" in d:
            re_, im_ = d["__complex__"]
            return complex(re_, im_)
        if "__tuple__" in d:
            return tuple(d["__tuple__"])
        if "__set__" in d:
            return set(d["__set__"])
        if "__bytes__" in d:
            return bytes(d["__bytes__"])
    return d

out_stream = sys.stdout
payload = json.loads(sys.stdin.read(), object_hook=_decode_hook)
code = payload["code"]
task = payload["task"]
result = {"ok": False, "err": ""}

_MBPP_NOT_NONE = ("check_str", "text_match_three", "text_starta_endb")


def _is_floats(x):
    # Mirrors evalplus.eval.is_floats: atol==0 + float expected -> 1e-6.
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)):
        return all(isinstance(i, float) for i in x)
    try:
        import numpy as _np
        if isinstance(x, _np.ndarray):
            return x.dtype == _np.float64 or x.dtype == _np.float32
    except Exception:
        pass
    return False


def _close(a, b, atol, rtol=1e-7):
    # Approximate counterpart of np.testing.assert_allclose (equal_nan=True).
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float, complex)) and isinstance(b, (int, float, complex)):
        try:
            if isinstance(a, complex) or isinstance(b, complex):
                ca, cb = complex(a), complex(b)
                an = (ca.real != ca.real) or (ca.imag != ca.imag)
                bn = (cb.real != cb.real) or (cb.imag != cb.imag)
                if an or bn:
                    return an and bn
                return abs(ca - cb) <= atol + rtol * abs(cb)
            fa, fb = float(a), float(b)
            if math.isnan(fb):
                return math.isnan(fa)
            if math.isinf(fb):
                return fa == fb
            return abs(fa - fb) <= atol + rtol * abs(fb)
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, atol, rtol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_close(a[k], b[k], atol, rtol) for k in a)
    return False


def _verdict(ok, msg):
    result["ok"] = bool(ok)
    result["err"] = "" if ok else msg


try:
    ref_ns, cand_ns = {}, {}
    if task["source"] == "humanevalplus":
        ref_src = task["prompt"] + "\n" + task["canonical_solution"]
    else:
        ref_src = task["canonical_solution"]
    # Redirect any prints from reference/candidate code to stderr so stdout
    # carries only the final JSON verdict.
    with contextlib.redirect_stdout(sys.stderr):
        exec(compile(ref_src, "<ref>", "exec"), ref_ns, ref_ns)
        exec(compile(code, "<cand>", "exec"), cand_ns, cand_ns)

        ep = task["entry_point"]
        if ep not in cand_ns:
            _verdict(False, f"MissingEntryPoint: function `{ep}` not defined")
        else:
            ref_fn, cand_fn = ref_ns[ep], cand_ns[ep]
            dataset = "humaneval" if task["source"] == "humanevalplus" else "mbpp"
            atol = float(task.get("atol", 0.0) or 0.0)
            all_inputs = task["base_input"] + task["plus_input"]
            for idx, inp in enumerate(all_inputs):
                exp = ref_fn(*copy.deepcopy(inp))
                got = cand_fn(*copy.deepcopy(inp))
                try:
                    exact = bool(got == exp)
                except Exception:
                    exact = False
                ok = exact
                # ---- EvalPlus special oracles (evalplus.eval.unsafe_execute) ----
                if dataset == "mbpp":
                    if ep == "are_equivalent":
                        ok = True
                    elif ep == "sum_div":
                        ok = exact or (got == 0)
                    elif ep in _MBPP_NOT_NONE:
                        exp_nn = exp is not None
                        ok = (got == exp_nn) if isinstance(got, bool) else (exp_nn == (got is not None))
                # NOTE: EvalPlus 0.2.1's HumanEval/32 `find_zero` special assert
                # (_poly(*inp, out) <= atol) rejects the canonical solution itself on
                # 5/888 release inputs, which would make the 563/563 canonical gate
                # impossible. We therefore keep the generic differential comparison
                # (canonical output vs candidate, atol=1e-4) for find_zero.
                # ---- Generic: exact, else allclose(atol) when atol != 0 ----
                if not ok:
                    eff_atol = atol
                    if eff_atol == 0 and _is_floats(exp):
                        eff_atol = 1e-6
                    if eff_atol != 0 and _close(got, exp, eff_atol):
                        ok = True
                if not ok:
                    _verdict(False, f"AssertionError on input[{idx}]={repr(inp)[:120]}: expected {repr(exp)[:80]}, got {repr(got)[:80]}")
                    break
            else:
                _verdict(True, "")
except BaseException as e:
    _verdict(False, f"{type(e).__name__}: {e}")

print(json.dumps(result), file=out_stream)
sys.exit(0 if result["ok"] else 1)
"""


def _task_timeout_s(task):
    """Per-task oracle timeout derived from measured canonical runtime.

    verify_all_canonicals records ref_time_s (one pass of the canonical over all
    inputs). The worker runs reference + candidate, so allow ~3x that time plus
    margin, bounded to [3, 300] seconds so a slow Kaggle CPU cannot turn valid
    solutions (e.g. Mbpp/599) into spurious timeouts. Without a measurement
    (self-test tasks) use a generous 300s ceiling.
    """
    ref_t = task.get("ref_time_s")
    if ref_t is None:
        return 300.0
    return max(3.0, min(300.0, 3.0 * float(ref_t) + 1.5))


def verify_evalplus(code_str, task, timeout_s=None):
    """Verify candidate code against EvalPlus canonical solution via differential testing.

    Runs one isolated subprocess per candidate solution; loops over all
    base_input + plus_input inside that single subprocess (no per-input spawn overhead).
    Payloads use the lossless JSON codec (complex, tuple, set, bytes) because
    EvalPlus inputs contain all of these (e.g. Mbpp/124, 252, 580, 720).
    Comparison mirrors EvalPlus: exact equality, float allclose(atol), and the
    MBPP special oracles for are_equivalent / sum_div / output-not-None.
    (HumanEval/32 find_zero uses generic comparison; see the worker note.)
    Returns (ok, err).
    """
    if timeout_s is None:
        timeout_s = _task_timeout_s(task)
    payload = json.dumps(_json_pack({"code": code_str, "task": task, "timeout_s": timeout_s}))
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
    # The worker prints its JSON verdict as the last stdout line; parse from
    # the end so any stray output from user code cannot masquerade as a verdict.
    for line in reversed([ln for ln in (out or "").splitlines() if ln.strip()]):
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and "ok" in result:
            return bool(result["ok"]), str(result.get("err", "PASS" if result["ok"] else "FAILED"))
    if proc.returncode != 0:
        msg = ((err or "") + "\n" + (out or "")).strip().splitlines()
        return False, (msg[-1] if msg else "RuntimeError: process exited without result")[:500]
    return False, "OracleOutputError: worker produced no JSON verdict"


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
    # Printing inside candidate code must not corrupt the JSON verdict.
    ok3, msg3 = verify_evalplus("print('debug noise')\ndef add(a, b):\n    print('more noise')\n    return a + b", task)
    assert ok3, msg3
    ok4, msg4 = verify_evalplus("def add(a, b):\n    print('noise')\n    return a - b", task)
    assert not ok4 and "AssertionError" in msg4, msg4
    # Complex inputs must survive the JSON codec (Mbpp/124 in dev_diag, Mbpp/252 in promo_gate).
    ctask = {
        "source": "mbppplus",
        "entry_point": "square",
        "canonical_solution": "def square(z):\n    return z * z",
        "base_input": [[1 + 2j]],
        "plus_input": [[0.5j], [-1e-100j]],
        "atol": 1e-6,
    }
    ok5, msg5 = verify_evalplus("def square(z):\n    return z ** 2", ctask)
    assert ok5, msg5
    ok6, msg6 = verify_evalplus("def square(z):\n    return z", ctask)
    assert not ok6 and "AssertionError" in msg6, msg6
    # Tuple inputs must survive the JSON codec (Mbpp/580, 720, 106, 793).
    ttask = {
        "source": "mbppplus",
        "entry_point": "add_tuple",
        "canonical_solution": "def add_tuple(t, d):\n    return t + (d,)",
        "base_input": [[(1, 2), {"a": 3}]],
        "plus_input": [[(4,), {}]],
        "atol": 0.0,
    }
    ok7, msg7 = verify_evalplus("def add_tuple(t, d):\n    return t + (d,)", ttask)
    assert ok7, msg7
    ok8, msg8 = verify_evalplus("def add_tuple(t, d):\n    return list(t) + [d]", ttask)
    assert not ok8, "tuple input was downgraded to list"
    # EvalPlus special oracle: text_match_three checks output is not None (re.Match != re.Match).
    ntask = {
        "source": "mbppplus",
        "entry_point": "text_match_three",
        "canonical_solution": "import re\ndef text_match_three(text):\n    return re.search('ab{3}?', text)",
        "base_input": [["abbb"]],
        "plus_input": [["xyz"]],
        "atol": 0.0,
    }
    ok9, msg9 = verify_evalplus("import re\ndef text_match_three(text):\n    return re.search('ab{3}?', text)", ntask)
    assert ok9, msg9
    ok10, msg10 = verify_evalplus("def text_match_three(text):\n    return None", ntask)
    assert not ok10 and "AssertionError" in msg10, msg10


_oracle_selftest()
print("Oracle self-test passed (pass / fail).")


def verify_all_canonicals(splits):
    """100% oracle self-test: verify canonical_solution passes verify_evalplus
    across every task in all splits (dev_diag + cand_select + anchor +
    promo_gate + sealed_final). Catches harness bugs before trusting pass@1.

    Also records measured per-task canonical runtime (`ref_time_s`) so
    verify_evalplus sets a task-appropriate subprocess timeout on later evals
    (the slowest EvalPlus canonical, Mbpp/599, takes ~15s for one pass).
    """
    failures = []
    total = 0
    for split_name, tasks in splits.items():
        for t in tasks:
            total += 1
            canonical = reference_solution(t)
            t0 = time.time()
            ok, err = verify_evalplus(canonical, t, timeout_s=600.0)
            elapsed = time.time() - t0
            # The worker runs reference + candidate(canonical); one pass ~ elapsed / 2.
            t["ref_time_s"] = round(max(0.01, elapsed / 2.0), 4)
            if not ok:
                failures.append((split_name, t["task_id"], err))
    print(f"Canonical oracle check: {total - len(failures)}/{total} canonicals pass verify_evalplus")
    if failures:
        print("CANONICAL FAILURES:")
        for split_name, task_id, err in failures[:20]:
            print(f"  {split_name}/{task_id}: {err[:240]}")
        raise RuntimeError(f"{len(failures)}/{total} canonical solutions FAILED verify_evalplus — harness bug, do not trust pass@1")
    save_json_atomic(f"{ROOT}/splits/evalplus_4tier.json", splits)
    slowest = sorted(((t.get("ref_time_s", 0.0), t["task_id"]) for tasks in splits.values() for t in tasks), reverse=True)[:5]
    print("Canonical runtime recorded | slowest ref_time_s:", [(tid, rt) for rt, tid in slowest])
    print("All canonical solutions verified — oracle is sound.")


if RUN_CANONICAL_SELF_TEST:
    verify_all_canonicals(SPLITS)
else:
    print(
        "Canonical oracle self-test skipped (RUN_CANONICAL_SELF_TEST=False); "
        f"pinned manifest verified: {MANIFEST['manifest_sha256']}"
    )
    _n_ref = sum(1 for _rows in SPLITS.values() for _t in _rows if _t.get("ref_time_s") is not None)
    _n_all = sum(len(_rows) for _rows in SPLITS.values())
    if _n_ref == _n_all:
        print(f"Using embedded v10 Kaggle ref_time_s for per-task oracle timeouts ({_n_ref}/{_n_all} tasks).")
    else:
        print(f"WARNING: ref_time_s present for {_n_ref}/{_n_all} tasks; missing tasks use 300s default timeout.")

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


def clear_cuda_cache():
    """Release Python references and cached blocks on every visible GPU."""
    gc.collect()
    for _dev_idx in range(torch.cuda.device_count()):
        with torch.cuda.device(_dev_idx):
            torch.cuda.empty_cache()


def cuda_mem_mb(device_idx=0):
    return (
        round(torch.cuda.memory_allocated(device_idx) / 1e6, 1),
        round(torch.cuda.memory_reserved(device_idx) / 1e6, 1),
    )


def cuda_peak_mem_mb(device_idx=0):
    return (
        round(torch.cuda.max_memory_allocated(device_idx) / 1e6, 1),
        round(torch.cuda.max_memory_reserved(device_idx) / 1e6, 1),
    )


def load_base_model(device_idx=0):
    kwargs = dict(
        quantization_config=bnb_config,
        device_map={"": int(device_idx)},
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


def load_adapter_model(device_idx=0, adapter_dir=None):
    base = load_base_model(device_idx)
    return PeftModel.from_pretrained(base, adapter_dir) if adapter_dir else base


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


_TOKENIZER_LOCK = threading.Lock()


def _model_device(model):
    if model is not None:
        dev = getattr(model, "device", None)
        if dev is not None and str(dev) != "meta":
            return torch.device(dev)
        try:
            for param in model.parameters():
                if param.device.type != "meta":
                    return torch.device(param.device)
        except Exception:
            pass
    return torch.device(DEVICE)


@torch.inference_mode()
def _generate_formatted_batch(model, formatted, max_new_tokens, temperature, top_p=TOP_P, max_length=MAX_SEQ_LEN):
    """Tokenize already-formatted prompts and generate one batch of completions.

    `max_length=None` disables truncation, which is needed for truncation-rescue
    continuations whose appended suffix must never be cut off on the left.
    """
    device = _model_device(model)
    model.eval()
    with _TOKENIZER_LOCK:
        tokenizer.padding_side = "left"
        tok_kwargs = dict(return_tensors="pt", padding=True)
        if max_length is not None:
            tok_kwargs.update(truncation=True, max_length=max_length)
        inputs = tokenizer(formatted, **tok_kwargs).to(device)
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
    with _TOKENIZER_LOCK:
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
    n_tokens = int((gen_tokens != tokenizer.pad_token_id).sum().item())
    return decoded, n_tokens


@torch.inference_mode()
def generate_batch(model, prompts, max_new_tokens=512, temperature=0.7, top_p=TOP_P, enable_thinking=False):
    with _TOKENIZER_LOCK:
        formatted = [_chat_template(p, enable_thinking=enable_thinking) for p in prompts]
    return _generate_formatted_batch(
        model, formatted, max_new_tokens=max_new_tokens, temperature=temperature,
        top_p=top_p, max_length=MAX_SEQ_LEN,
    )


@torch.inference_mode()
def generate_continuation_batch(
    model, full_prompts, max_new_tokens=THINK_CONTINUATION_MAX_NEW_TOKENS,
    temperature=THINK_CONTINUATION_TEMPERATURE, top_p=TOP_P,
):
    """Continue already-formed full text prompts (chat template + truncated trace + suffix)."""
    return _generate_formatted_batch(
        model, full_prompts, max_new_tokens=max_new_tokens, temperature=temperature,
        top_p=top_p, max_length=None,
    )


def _generate_one_model(model, prompts, batch_size, max_new_tokens, temperature, enable_thinking, raw_prompts=False):
    dev = _model_device(model)
    ctx = torch.cuda.device(dev) if dev.type == "cuda" and torch.cuda.is_available() else None
    if ctx is not None:
        with ctx:
            return _generate_one_model_inner(
                model, prompts, batch_size, max_new_tokens, temperature, enable_thinking, raw_prompts
            )
    return _generate_one_model_inner(
        model, prompts, batch_size, max_new_tokens, temperature, enable_thinking, raw_prompts
    )


def _generate_one_model_inner(model, prompts, batch_size, max_new_tokens, temperature, enable_thinking, raw_prompts=False):
    outs = []
    for i in range(0, len(prompts), batch_size):
        if raw_prompts:
            batch_outs, _ = generate_continuation_batch(
                model, prompts[i:i + batch_size], max_new_tokens=max_new_tokens, temperature=temperature,
            )
        else:
            batch_outs, _ = generate_batch(
                model, prompts[i:i + batch_size], max_new_tokens=max_new_tokens,
                temperature=temperature, enable_thinking=enable_thinking,
            )
        outs.extend(batch_outs)
    return outs


def generate_prompts_sharded(
    models, prompts, batch_size, max_new_tokens, temperature, enable_thinking=False, raw_prompts=False,
):
    """Generate prompts with one model per GPU, splitting prompts into contiguous chunks.

    Output order matches the input prompt order. With a single model this is a
    plain batched generation loop; with two T4s each GPU runs its own replica
    concurrently so high-token thinking rollouts roughly double throughput.
    `raw_prompts=True` sends prompts directly to continuation generation without
    applying the chat template (used for truncation-rescue continuations).
    """
    if not prompts:
        return []
    if not isinstance(models, (list, tuple)):
        models = [models]
    models = list(models)
    if not models:
        raise ValueError("generate_prompts_sharded requires at least one model")
    if len(models) == 1 or len(prompts) == 1:
        return _generate_one_model(
            models[0], prompts, batch_size, max_new_tokens, temperature, enable_thinking, raw_prompts
        )
    n = min(len(models), len(prompts))
    base, rem = divmod(len(prompts), n)
    chunks, start = [], 0
    for idx in range(n):
        size = base + (1 if idx < rem else 0)
        chunks.append(prompts[start:start + size])
        start += size

    def _run(idx):
        return _generate_one_model(
            models[idx], chunks[idx], batch_size, max_new_tokens, temperature, enable_thinking, raw_prompts
        )

    with ThreadPoolExecutor(max_workers=n) as pool:
        parts = list(pool.map(_run, range(n)))
    outs = []
    for part in parts:
        outs.extend(part)
    return outs


def summarize_error_taxonomy(details):
    """Bucket failed-task error strings so prompt/oracle problems are visible
    separately from genuine logic failures. ok rows are omitted."""
    cats = {}
    for d in details:
        if d.get("ok"):
            continue
        err = str(d.get("err") or "")
        if err.startswith("AssertionError"):
            key = "AssertionError"
        elif err.startswith("MissingEntryPoint"):
            key = "MissingEntryPoint"
        elif err.startswith("TimeoutError"):
            key = "TimeoutError"
        elif err.startswith("OracleOutputError"):
            key = "OracleOutputError"
        elif err.startswith("TruncatedThinkError"):
            key = "TruncatedThinkError"
        else:
            key = (err.split(":", 1)[0].strip() or "unknown")[:48]
        cats[key] = cats.get(key, 0) + 1
    return dict(sorted(cats.items(), key=lambda kv: (-kv[1], kv[0])))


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
    err_taxonomy = summarize_error_taxonomy(details)
    result = {
        "split": split_name,
        "pass@1": passed / max(len(tasks), 1),
        "passed": passed,
        "n": len(tasks),
        "gen_sec": round(gen_sec, 2),
        "tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / max(gen_sec, 1e-6), 2),
        "error_taxonomy": err_taxonomy,
        "details": details,
    }
    think_tag = " [thinking]" if enable_thinking else ""
    print(
        f"  [{split_name}{think_tag}] pass@1={result['pass@1']:.3f} ({passed}/{result['n']}) "
        f"| gen={gen_sec:.1f}s | {result['tokens_per_sec']:.1f} tok/s"
    )
    if err_taxonomy:
        print(f"  [{split_name}] error taxonomy: {err_taxonomy}")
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
        clear_cuda_cache()
    return results


def mine_asymmetric_frontier(models, tasks, k_rollouts=4, batch_size_think=THINK_BATCH_SIZE, target_examples=TARGET_TRAIN_EXAMPLES):
    """Two-stage asymmetric mining.

    Stage A (fast): greedy pass@1 filter (enable_thinking=False) on all tasks.
    Drop everything already solved — zero gradient signal.
    Stage B (asymmetric): enable_thinking=True, k rollouts + CE-SCoRe repair
    ONLY on tasks that failed Stage A. Cuts mining compute ~2x while guaranteeing
    100% of mined examples are genuine pass@1 failures being amortized.

    `models` may be a single model or a list of replicas (one per GPU). Replicas
    are sharded across prompts for every generation stage. A task is dropped from
    later Stage B rollouts after its first verified win; Stage B stops entirely
    once `target_examples` verified synthetic examples have been collected.
    """
    t0 = time.time()
    if not isinstance(models, (list, tuple)):
        models = [models]
    models = list(models)
    if not models:
        raise ValueError("mine_asymmetric_frontier requires at least one model")

    # Stage A: Fast greedy pass@1 filter (enable_thinking=False)
    pass1_prompts = [make_solve_prompt(t) for t in tasks]
    fast_preds = generate_prompts_sharded(
        models, pass1_prompts, batch_size=8, max_new_tokens=MAX_NEW_TOKENS_SOLVE,
        temperature=0.0, enable_thinking=False,
    )

    failed_tasks = []
    fast_replay_examples = []
    for t, raw in zip(tasks, fast_preds):
        code = extract_python_code(raw)
        ok, _ = verify_evalplus(code, t) if code else (False, "EmptyCode")
        if not ok:
            failed_tasks.append(t)
        else:
            # On-policy greedy replay: the model's own verified pass@1 solution in
            # its exact eval-time token distribution (anchors against forgetting).
            fast_replay_examples.append({
                "prompt": make_solve_prompt(t),
                "completion": f"```python\n{code}\n```",
                "weight": 0.8,
                "source": "on_policy_fast_replay",
                "task_id": t["task_id"],
            })
    fast_solved = len(fast_replay_examples)
    print(
        f"Stage A fast pass@1 filter: {fast_solved}/{len(tasks)} already solved "
        f"(captured {len(fast_replay_examples)} on-policy replay examples); "
        f"mining {len(failed_tasks)} failed tasks with thinking=True on {len(models)} model replica(s)"
    )

    # Stage B: Heavy thinking rollouts (enable_thinking=True) ONLY on fast-pass@1 failures
    train_examples, repair_queue = [], []
    stats = {
        "fast_solved": fast_solved,
        "frontier": 0,
        "unsolved": 0,
        "repaired": 0,
        "repair_attempts": 0,
        "stage_b_rollouts": 0,
        "truncated_think": 0,
        "think_rescue_attempts": 0,
        "think_rescue_codes": 0,
        "think_rescue_wins": 0,
        "stage_c_rollouts": 0,
        "stage_c_truncated": 0,
    }
    rollout_results = {t["task_id"]: [] for t in failed_tasks}
    frontier_ids = set()

    for r in range(k_rollouts):
        active_tasks = [t for t in failed_tasks if t["task_id"] not in frontier_ids]
        if not active_tasks:
            break
        if len(train_examples) >= target_examples:
            print(f"  Stage B reached target_examples={target_examples}; stopping early at rollout {r + 1}/{k_rollouts}")
            break
        prompts = [make_solve_prompt(t) for t in active_tasks]
        outs = generate_prompts_sharded(
            models, prompts, batch_size=batch_size_think, max_new_tokens=MAX_NEW_TOKENS_THINK,
            temperature=TEMPERATURE_SOLVE, enable_thinking=True,
        )
        stats["stage_b_rollouts"] += len(active_tasks)
        initial_codes = [extract_python_code(raw, require_end_think=True) for raw in outs]
        truncated_idx = [
            i for i, raw in enumerate(outs)
            if not initial_codes[i] and "</think>" not in str(raw)
        ]
        rescued_by_idx = {}
        rescued_codes_r = 0
        rescued_wins_r = 0
        if truncated_idx:
            stats["truncated_think"] += len(truncated_idx)
            stats["think_rescue_attempts"] += len(truncated_idx)
            # Option B: keep the already-computed thinking tokens and force a
            # short final-answer continuation instead of discarding the rollout.
            continuation_prompts = [
                _chat_template(prompts[i], enable_thinking=True) + outs[i] + THINK_CONTINUATION_SUFFIX
                for i in truncated_idx
            ]
            continuations = generate_prompts_sharded(
                models, continuation_prompts, batch_size=batch_size_think,
                max_new_tokens=THINK_CONTINUATION_MAX_NEW_TOKENS,
                temperature=THINK_CONTINUATION_TEMPERATURE,
                enable_thinking=True, raw_prompts=True,
            )
            for i, cont in zip(truncated_idx, continuations):
                merged = outs[i] + THINK_CONTINUATION_SUFFIX + cont
                rescue_code = extract_python_code(merged, require_end_think=True)
                if rescue_code:
                    rescued_by_idx[i] = rescue_code
                    rescued_codes_r += 1
                    stats["think_rescue_codes"] += 1
        n_ok_r = 0
        for i, (t, raw) in enumerate(zip(active_tasks, outs)):
            code = initial_codes[i]
            rescued = False
            if not code and i in rescued_by_idx:
                code = rescued_by_idx[i]
                rescued = True
            ok, err = verify_evalplus(code, t) if code else (False, "TruncatedThinkError")
            n_ok_r += int(ok)
            res = rollout_results[t["task_id"]]
            res.append({"code": code, "ok": ok, "err": err})
            if ok:
                frontier_ids.add(t["task_id"])
                stats["frontier"] += 1
                if rescued:
                    rescued_wins_r += 1
                    stats["think_rescue_wins"] += 1
                # Early stopping censors later rollouts; p_hat is estimated from
                # the rollouts actually run for this task.
                p_hat = sum(1 for row in res if row["ok"]) / max(len(res), 1)
                fisher_w = max(0.5, 1.0 + 4.0 * p_hat * (1.0 - p_hat))
                train_examples.append({
                    "prompt": make_solve_prompt(t),
                    "completion": f"```python\n{code}\n```",
                    "weight": fisher_w,
                    "source": "think_amortized",
                })
        print(
            f"  Stage B rollout {r + 1}/{k_rollouts}: {n_ok_r}/{len(active_tasks)} solved with thinking=True "
            f"| frontier={stats['frontier']} | truncated={len(truncated_idx)} "
            f"| rescued={rescued_wins_r}/{len(truncated_idx)} (codes={rescued_codes_r})"
        )

    # Tasks with no verified win across sampled rollouts are candidates for repair.
    for t in failed_tasks:
        if t["task_id"] in frontier_ids:
            continue
        stats["unsolved"] += 1
        losses = [row for row in rollout_results[t["task_id"]] if not row["ok"] and row["code"]]
        if losses:
            repair_queue.append((t, losses[0]))

    # Stage C: CE-SCoRe Repair -> amortize ONLY single-shot clean solutions
    # (no REPAIR_TEMPLATE dilution; repaired_trace not used as a training target).
    # Repair runs with enable_thinking=False: REPAIR_TEMPLATE already asks for a
    # brief diagnosis + corrected code, and thinking=True blew the 2048-token
    # budget on 100% of repair prompts (71/71 truncated in v3).
    stats["repair_attempts"] = len(repair_queue)
    if repair_queue and len(train_examples) < target_examples:
        rep_prompts = [
            REPAIR_TEMPLATE.format(prompt=t["prompt"], bad_code=loss["code"], error=loss["err"])
            for t, loss in repair_queue
        ]
        rep_outs = generate_prompts_sharded(
            models, rep_prompts, batch_size=batch_size_think, max_new_tokens=MAX_NEW_TOKENS_REPAIR,
            temperature=TEMPERATURE_REPAIR, enable_thinking=False,
        )
        stats["stage_c_rollouts"] = len(repair_queue)
        for (t, _), rep_raw in zip(repair_queue, rep_outs):
            fixed = extract_python_code(rep_raw)
            if not fixed:
                stats["stage_c_truncated"] += 1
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
        print(f"  Stage C repair: {stats['repaired']}/{stats['repair_attempts']} repaired (non-thinking)")

    # Cap at target_examples to avoid over-training on a single generation
    if len(train_examples) > target_examples:
        train_examples = train_examples[:target_examples]

    gpu_mins = (time.time() - t0) / 60.0
    info = {
        "n_tasks": len(tasks),
        "k_rollouts": k_rollouts,
        "fast_solved": fast_solved,
        "n_models": len(models),
        "gpu_mins": round(gpu_mins, 3),
        "fast_replay_examples": fast_replay_examples,
    }
    return train_examples, stats, gpu_mins, info


def save_mine_cache(cache_dir, gen, synth_examples, fast_replay_examples, stats, mine_mins,
                    mining_info, k_rollouts, manifest_sha):
    """Persist mined artifacts so O-LoRA hyperparameter sweeps can skip re-mining."""
    os.makedirs(cache_dir, exist_ok=True)
    rows = [{"kind": "synth", **ex} for ex in synth_examples]
    rows += [{"kind": "on_policy_replay", **ex} for ex in fast_replay_examples]
    path = f"{cache_dir}/mined_gen{gen}.jsonl"
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(_json_pack(row)) + "\n")
    os.replace(tmp, path)
    meta = {
        "gen": gen,
        "k_rollouts": k_rollouts,
        "manifest_sha256": manifest_sha,
        "stats": stats,
        "mine_mins": round(mine_mins, 3),
        "mining_info": mining_info,
    }
    meta_path = f"{cache_dir}/mined_gen{gen}.meta.json"
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(_json_pack(meta), f, indent=2)
    os.replace(tmp_meta, meta_path)
    return path


def load_mine_cache(cache_dirs, gen, k_rollouts, manifest_sha):
    """Load a matching mined cache (first hit); returns None on miss/mismatch."""
    for d in cache_dirs:
        path = f"{d}/mined_gen{gen}.jsonl"
        meta_path = f"{d}/mined_gen{gen}.meta.json"
        if not (os.path.exists(path) and os.path.exists(meta_path)):
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f, object_hook=json_object_hook)
        if meta.get("k_rollouts") != k_rollouts or meta.get("manifest_sha256") != manifest_sha:
            continue
        synth, replay = [], []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line, object_hook=json_object_hook)
                kind = row.pop("kind", None)
                if kind == "synth":
                    synth.append(row)
                elif kind == "on_policy_replay":
                    replay.append(row)
        return {
            "synth_examples": synth,
            "fast_replay_examples": replay,
            "stats": meta["stats"],
            "mine_mins": 0.0,  # no GPU mining spent in this session
            "mining_info": meta.get("mining_info", {}),
            "source_path": path,
        }
    return None


def assemble_training_batch(synth_examples, external_pool, on_policy_pool, gen, seed=SEED,
                            replay_fraction=REPLAY_FRACTION, on_policy_target=ON_POLICY_REPLAY_TARGET):
    """Mix verified synthetic + canonical external replay + on-policy greedy replay.

    G4: synthetic ratio <= SYNTHETIC_CAP. G5: external+replay ratio >= EXTERNAL_MIN
    (here reported both as all replay and as human-canonical-only share).
    """
    n_synth = len(synth_examples)
    n_external = min(len(external_pool), max(3, math.ceil(n_synth * replay_fraction)))
    external_replay = random.Random(seed + gen).sample(external_pool, n_external)
    n_on_policy = min(len(on_policy_pool), on_policy_target)
    on_policy_replay = (
        random.Random(seed + gen + 1000).sample(on_policy_pool, n_on_policy) if n_on_policy else []
    )
    replay_examples = external_replay + on_policy_replay
    n_replay = len(replay_examples)
    total = max(n_synth + n_replay, 1)
    synthetic_ratio = n_synth / total
    external_ratio = n_replay / total
    human_external_ratio = len(external_replay) / total
    distinct_ratio = len({ex["completion"] for ex in synth_examples}) / max(n_synth, 1)
    if synthetic_ratio > SYNTHETIC_CAP or human_external_ratio < EXTERNAL_MIN:
        raise RuntimeError(
            f"Data mix violates G4/G5: synth={synthetic_ratio:.3f}, human_external={human_external_ratio:.3f}"
        )
    mix = {
        "n_synth": n_synth,
        "n_replay": n_replay,
        "n_external_replay": len(external_replay),
        "n_on_policy_replay": len(on_policy_replay),
        "synthetic_ratio": synthetic_ratio,
        "external_ratio": external_ratio,
        "human_external_ratio": human_external_ratio,
        "distinct_ratio": distinct_ratio,
    }
    return synth_examples + replay_examples, mix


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
    """Linear warmup (10% of optimizer steps) + single cosine decay to ~0."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(1.0, max(0.0, progress))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _epoch_selection_score(select_pass1, retention_pass1=None, parent_retention_pass1=None):
    """Net epoch score: select pass@1 minus any retention drop vs the parent."""
    score = float(select_pass1)
    if retention_pass1 is not None and parent_retention_pass1 is not None:
        score -= max(0.0, float(parent_retention_pass1) - float(retention_pass1))
    return score


def lora_base_drift(peft_model):
    """Sum of ||B @ A||_F^2 over LoRA modules: squared distance of Delta W from 0.

    Uses ||B @ A||_F^2 = tr((B^T B)(A A^T)) so the penalty and its gradient cost
    O(r^2 (d_in + d_out)) and never materialize the (d_out, d_in) delta W.
    Materializing B @ A for Qwen3-4B would allocate ~14 GB fp32 per forward.
    """
    a_params, b_params = {}, {}
    for name, param in peft_model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_A" in name:
            a_params[name.replace("lora_A", "lora_anchor")] = param
        elif "lora_B" in name:
            b_params[name.replace("lora_B", "lora_anchor")] = param
    total = None
    for key, a in a_params.items():
        b = b_params.get(key)
        if b is None:
            continue
        af, bf = a.float(), b.float()
        gram_b = torch.matmul(bf.transpose(0, 1), bf)  # (r, r) = B^T B
        gram_a = torch.matmul(af, af.transpose(0, 1))  # (r, r) = A A^T
        term = torch.sum(gram_b * gram_a)  # tr((B^T B)(A A^T)) == ||B A||_F^2
        total = term if total is None else total + term
    if total is None:
        return torch.tensor(0.0, device=DEVICE)
    return total


def ast_normalize_code(code: str) -> str:
    """Strip markdown fences, remove docstrings via AST, unparse for uniform format.

    Verified safe on all 166 mined_gen1.jsonl entries (round-trip parses, no __doc__ refs,
    37/37 behavioral equivalence under verify_evalplus). Eliminates the docstring-vs-raw-code
    format clash that caused logit churn in 1p5b_verify1.
    """
    s = code.strip()
    if s.startswith("```python"):
        s = s[len("```python"):]
    elif s.startswith("```"):
        s = s[len("```"):]
    if s.endswith("```"):
        s = s[:-3]
    s = s.strip()
    if not s:
        return s
    tree = ast.parse(s)

    class _DocstringRemover(ast.NodeTransformer):
        @staticmethod
        def _strip_body(body):
            i = 0
            while i < len(body):
                stmt = body[i]
                if (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    body.pop(i)
                else:
                    i += 1
            return body

        def visit_Module(self, node):
            self._strip_body(node.body)
            self.generic_visit(node)
            return node

        def visit_FunctionDef(self, node):
            self._strip_body(node.body)
            self.generic_visit(node)
            return node

        def visit_AsyncFunctionDef(self, node):
            self._strip_body(node.body)
            self.generic_visit(node)
            return node

        def visit_ClassDef(self, node):
            self._strip_body(node.body)
            self.generic_visit(node)
            return node

    _DocstringRemover().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def sequence_log_probs(model, input_ids, labels):
    """Sum of log-probs of completion tokens (where labels != -100).

    input_ids: [1, T], labels: [1, T] with -100 for prompt/masked positions.
    Returns scalar tensor: sum_t log P(y_t | x, y_<t).
    """
    out = model(input_ids=input_ids)
    logits = out.logits  # [1, T, V]
    shift_logits = logits[..., :-1, :]  # [1, T-1, V]
    shift_labels = labels[..., 1:]  # [1, T-1]
    log_probs = torch.log_softmax(shift_logits, dim=-1)  # [1, T-1, V]
    token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # [1, T-1]
    mask = (shift_labels != -100)
    return (token_log_probs * mask).sum(dim=1)  # [1]


def precompute_dpo_ref_data(peft_model, tokenizer, dpo_pairs, kl_replay_examples):
    """Precompute reference data for DPO + KL-Replay using the frozen base model.

    Runs ONE inference-mode pass with disable_adapter() over all pairs/examples.
    Returns (ref_logps, kl_ref_data) where:
      ref_logps: list of (ref_logp_pos, ref_logp_neg) scalar floats per DPO pair
      kl_ref_data: list of (top64_probs, top64_indices, tail_mass) per KL-replay example
    """
    ref_logps = []
    kl_ref_data = []

    with torch.inference_mode():
        with peft_model.disable_adapter():
            peft_model.eval()
            # ---- DPO pairs: ref log-probs for y+ and y- ----
            for pair in dpo_pairs:
                pos_ids = torch.tensor(pair["pos_input_ids"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                pos_labels = torch.tensor(pair["pos_labels"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                neg_ids = torch.tensor(pair["neg_input_ids"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                neg_labels = torch.tensor(pair["neg_labels"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                ref_logp_pos = float(sequence_log_probs(peft_model, pos_ids, pos_labels))
                ref_logp_neg = float(sequence_log_probs(peft_model, neg_ids, neg_labels))
                ref_logps.append((ref_logp_pos, ref_logp_neg))
                del pos_ids, pos_labels, neg_ids, neg_labels

            # ---- KL-replay examples: top-64 reference probs + indices + tail mass ----
            for ex in kl_replay_examples:
                ids = torch.tensor(ex["input_ids"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                labels = torch.tensor(ex["labels"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                out = peft_model(input_ids=ids)
                logits = out.logits  # [1, T, V]
                shift_logits = logits[..., :-1, :]  # [1, T-1, V]
                shift_labels = labels[..., 1:]  # [1, T-1]
                # Completion positions only
                comp_mask = (shift_labels != -100)  # [1, T-1]
                comp_logits = shift_logits[0][comp_mask[0]]  # [T_comp, V]
                comp_labels = shift_labels[0][comp_mask[0]]  # [T_comp]
                # Top-64 per completion position
                probs = torch.softmax(comp_logits.float(), dim=-1)  # [T_comp, V] fp32 for stability
                top_probs, top_indices = torch.topk(probs, TOP_K_KL, dim=-1)  # [T_comp, 64]
                tail_mass = 1.0 - top_probs.sum(dim=-1)  # [T_comp]
                kl_ref_data.append((
                    top_probs.half().cpu(),  # fp16 for storage
                    top_indices.cpu(),
                    tail_mass.half().cpu(),
                ))
                del ids, labels, out, logits, shift_logits, shift_labels, comp_mask
                del comp_logits, comp_labels, probs, top_probs, top_indices, tail_mass

            peft_model.train()

    return ref_logps, kl_ref_data


def train_dpo_kl_replay_lora(
    base_model, tokenizer, dpo_pairs, kl_replay_examples, ref_logps, kl_ref_data,
    archive_dirs, out_dir, epochs=3, lr=LR_DPO, weight_decay=WEIGHT_DECAY, seed=SEED,
    lam_base=LAM_BASE_DPO, cand_select_tasks=None, retention_tasks=None,
    parent_cand_select_pass1=None, parent_select_pass1=None, parent_retention_pass1=None,
):
    """Train a LoRA adapter with DPO + KL-Replay + base-anchor drift.

    Loss per step:
      L = L_DPO(β=0.1) + LAM_NLL * L_NLL(y+) + LAM_KL * KL(π_θ||π_ref) + lam_base * ||BA||_F^2

    DPO pairs provide (y+, y-) preference data with precomputed ref_logps.
    KL-replay examples provide anchor preservation via token-level KL against
    precomputed top-64 reference probs + tail bucket (0 extra forward passes in training).
    """
    t0 = time.time()
    base_model.config.use_cache = False
    gc_kwargs = {"use_reentrant": False}
    try:
        model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kwargs
        )
    except TypeError:
        model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()
    gc_layers = [m for m in peft_model.modules() if getattr(m, "gradient_checkpointing", False)]
    if not gc_layers:
        raise RuntimeError("Gradient checkpointing is not enabled on any decoder layer; refusing to train")
    if not all(m.training for m in gc_layers):
        raise RuntimeError("Gradient-checkpointed layers are not in training mode; refusing to train")
    print(
        f"  DPO Training setup | gc_layers={len(gc_layers)} | train_mode={peft_model.training} "
        f"| CUDA allocated/reserved MB={cuda_mem_mb(0)}"
    )
    prior_A = collect_prior_lora_A(archive_dirs)

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters after get_peft_model")

    # ---- Encode DPO pairs and KL-replay examples ----
    encoded = []  # list of dicts: {"type": "dpo"|"kl_replay", ...}
    rng = random.Random(seed)

    for i, pair in enumerate(dpo_pairs):
        ref_logp_pos, ref_logp_neg = ref_logps[i]
        # Tokenize prompt + y+
        p_txt = _chat_template(pair["prompt"], enable_thinking=False)
        pos_full_txt = p_txt + pair["y+"] + tokenizer.eos_token
        neg_full_txt = p_txt + pair["y-"] + tokenizer.eos_token
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        pos_f_ids = tokenizer(pos_full_txt, add_special_tokens=False, truncation=True, max_length=MAX_SEQ_LEN)["input_ids"]
        neg_f_ids = tokenizer(neg_full_txt, add_special_tokens=False, truncation=True, max_length=MAX_SEQ_LEN)["input_ids"]
        if len(pos_f_ids) <= len(p_ids) or len(neg_f_ids) <= len(p_ids):
            continue
        pos_labels = [-100] * len(p_ids) + pos_f_ids[len(p_ids):]
        neg_labels = [-100] * len(p_ids) + neg_f_ids[len(p_ids):]
        encoded.append({
            "type": "dpo",
            "pos_input_ids": pos_f_ids,
            "pos_labels": pos_labels,
            "neg_input_ids": neg_f_ids,
            "neg_labels": neg_labels,
            "ref_logp_pos": ref_logp_pos,
            "ref_logp_neg": ref_logp_neg,
            "weight": float(pair.get("weight", 1.0)),
            "prompt_len": len(p_ids),
        })

    for i, ex in enumerate(kl_replay_examples):
        top64_probs, top64_indices, tail_mass = kl_ref_data[i]
        p_txt = _chat_template(ex["prompt"], enable_thinking=False)
        full_txt = p_txt + ex["completion"] + tokenizer.eos_token
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_txt, add_special_tokens=False, truncation=True, max_length=MAX_SEQ_LEN)["input_ids"]
        if len(f_ids) <= len(p_ids):
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        encoded.append({
            "type": "kl_replay",
            "input_ids": f_ids,
            "labels": labels,
            "top64_probs": top64_probs,
            "top64_indices": top64_indices,
            "tail_mass": tail_mass,
            "weight": float(ex.get("weight", 1.0)),
            "prompt_len": len(p_ids),
        })

    if not encoded:
        raise RuntimeError("No trainable examples remained after tokenization")

    steps_per_epoch = max(1, math.ceil(len(encoded) / GRAD_ACCUM))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(total_steps // 10, 1)
    global_step = 0

    best_epoch_dir = None
    best_epoch_score = -1e9
    best_epoch_pass1 = -1.0
    best_select_pass1 = None
    best_retention_pass1 = None
    selected_epoch = None
    epoch_scores = []
    history = []
    task_history = []
    drift_history = []
    train_peak_alloc_mb = 0.0
    train_peak_reserved_mb = 0.0

    kl_data_idx = 0  # index into kl_ref_data for kl_replay items

    for ep in range(epochs):
        ep_dir = f"{out_dir}/epoch_{ep + 1}"
        os.makedirs(ep_dir, exist_ok=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
        peft_model.train()
        rng.shuffle(encoded)
        total_loss = 0.0
        total_dpo_loss = 0.0
        total_nll_loss = 0.0
        total_kl_loss = 0.0
        total_drift = 0.0
        steps = 0
        cur_lr = lr
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
        optimizer.zero_grad(set_to_none=True)

        for step, item in enumerate(encoded):
            if item["type"] == "dpo":
                # ---- DPO forward: policy log-probs for y+ and y- ----
                pos_ids = torch.tensor(item["pos_input_ids"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                pos_labels = torch.tensor(item["pos_labels"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                neg_ids = torch.tensor(item["neg_input_ids"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                neg_labels = torch.tensor(item["neg_labels"], dtype=torch.long).unsqueeze(0).to(DEVICE)

                policy_logp_pos = sequence_log_probs(peft_model, pos_ids, pos_labels)
                policy_logp_neg = sequence_log_probs(peft_model, neg_ids, neg_labels)

                # DPO loss: -log σ(β * ((logp_θ(y+) - logp_ref(y+)) - (logp_θ(y-) - logp_ref(y-))))
                logit_pos = policy_logp_pos - item["ref_logp_pos"]
                logit_neg = policy_logp_neg - item["ref_logp_neg"]
                dpo_logit = DPO_BETA * (logit_pos - logit_neg)
                dpo_loss = -torch.log(torch.sigmoid(dpo_logit))

                # NLL on y+ (negative log likelihood under policy)
                nll_loss = -policy_logp_pos

                loss = dpo_loss + LAM_NLL * nll_loss
                total_dpo_loss += dpo_loss.item()
                total_nll_loss += nll_loss.item()

                del pos_ids, pos_labels, neg_ids, neg_labels

            elif item["type"] == "kl_replay":
                # ---- KL-Replay forward: policy log-probs + precomputed top-64 ref ----
                ids = torch.tensor(item["input_ids"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                labels = torch.tensor(item["labels"], dtype=torch.long).unsqueeze(0).to(DEVICE)
                out = peft_model(input_ids=ids)
                logits = out.logits  # [1, T, V]
                shift_logits = logits[..., :-1, :]  # [1, T-1, V]
                shift_labels = labels[..., 1:]  # [1, T-1]
                log_probs = torch.log_softmax(shift_logits, dim=-1)  # [1, T-1, V]
                comp_mask = (shift_labels != -100)[0]  # [T-1]
                comp_log_probs = log_probs[0][comp_mask]  # [T_comp, V]
                comp_labels = shift_labels[0][comp_mask]  # [T_comp]

                # Get precomputed ref data for this example
                top64_probs = item["top64_probs"].to(DEVICE).float()  # [T_comp, 64]
                top64_indices = item["top64_indices"].to(DEVICE)  # [T_comp, 64]
                tail_mass = item["tail_mass"].to(DEVICE).float()  # [T_comp]

                # Policy probs at reference top-64 indices
                policy_top_logp = comp_log_probs.gather(-1, top64_indices.unsqueeze(-1)).squeeze(-1)  # [T_comp, 64]
                policy_top_probs = torch.exp(policy_top_logp)  # [T_comp, 64]

                # KL contribution from top-64 indices
                kl_top = torch.sum(
                    policy_top_probs * (policy_top_logp - torch.log(top64_probs + 1e-12)),
                    dim=-1,
                )  # [T_comp]

                # KL contribution from tail bucket
                policy_tail_mass = 1.0 - policy_top_probs.sum(dim=-1)  # [T_comp]
                kl_tail = torch.where(
                    (policy_tail_mass > 0) & (tail_mass > 0),
                    policy_tail_mass * (torch.log(policy_tail_mass + 1e-12) - torch.log(tail_mass + 1e-12)),
                    torch.zeros_like(policy_tail_mass),
                )  # [T_comp]

                kl_loss = (kl_top + kl_tail).mean()
                loss = LAM_KL * kl_loss
                total_kl_loss += kl_loss.item()

                del ids, labels, out, logits, shift_logits, shift_labels, log_probs
                del comp_mask, comp_log_probs, comp_labels
                del top64_probs, top64_indices, tail_mass
                del policy_top_logp, policy_top_probs, kl_top, policy_tail_mass, kl_tail

            # ---- Base-anchor drift penalty ----
            base_drift = lora_base_drift(peft_model) if lam_base > 0 else torch.tensor(0.0, device=DEVICE)
            cur_lr = _cosine_lr_schedule(lr, global_step, total_steps, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            raw_loss = loss + lam_base * base_drift
            loss_scaled = raw_loss / GRAD_ACCUM
            loss_scaled.backward()
            total_loss += float(raw_loss.detach().item())
            total_drift += float(base_drift.detach().item())
            steps += 1
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(encoded):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            del raw_loss, loss_scaled, base_drift
            if item["type"] == "dpo":
                del dpo_loss, nll_loss, loss
            elif item["type"] == "kl_replay":
                del kl_loss, loss

        optimizer.zero_grad(set_to_none=True)
        del optimizer
        avg_loss = total_loss / max(steps, 1)
        history.append(round(avg_loss, 4))
        drift_history.append(round(total_drift / max(steps, 1), 4))
        peak_alloc_mb, peak_reserved_mb = cuda_peak_mem_mb(0)
        train_peak_alloc_mb = max(train_peak_alloc_mb, peak_alloc_mb)
        train_peak_reserved_mb = max(train_peak_reserved_mb, peak_reserved_mb)
        print(
            f"  Epoch {ep + 1}/{epochs} | avg_loss={avg_loss:.4f} "
            f"(dpo={total_dpo_loss/max(steps,1):.4f} nll={total_nll_loss/max(steps,1):.4f} "
            f"kl={total_kl_loss/max(steps,1):.4f}) | drift={total_drift/max(steps,1):.4f} "
            f"| last_lr={cur_lr:.2e} | CUDA MB={cuda_mem_mb(0)} | train peak MB=({peak_alloc_mb}, {peak_reserved_mb})"
        )

        # Save epoch snapshot
        peft_model.save_pretrained(ep_dir)
        print(f"  Saved epoch {ep + 1} snapshot -> {ep_dir}")

        # Evaluate on cand_select (select + retention slices) if gating enabled
        if cand_select_tasks is not None:
            jobs = {f"epoch{ep + 1}_cand_select": (cand_select_tasks, MAX_NEW_TOKENS_SOLVE)}
            if retention_tasks is not None:
                jobs[f"epoch{ep + 1}_retention"] = (retention_tasks, MAX_NEW_TOKENS_SOLVE)
            ep_eval = eval_with_adapter(ep_dir, jobs, enable_thinking=False)
            sel_res = ep_eval[f"epoch{ep + 1}_cand_select"]
            ep_select_pass1 = sel_res["pass@1"]
            ep_retention_pass1 = None
            if retention_tasks is not None:
                ret_res = ep_eval[f"epoch{ep + 1}_retention"]
                ep_retention_pass1 = ret_res["pass@1"]
                ep_pass1 = (sel_res["passed"] + ret_res["passed"]) / max(len(cand_select_tasks) + len(retention_tasks), 1)
            else:
                ep_pass1 = ep_select_pass1
            ep_score = _epoch_selection_score(ep_select_pass1, ep_retention_pass1, parent_retention_pass1)
            epoch_scores.append({
                "epoch": ep + 1,
                "pass@1": round(ep_pass1, 4),
                "select_pass@1": round(ep_select_pass1, 4),
                "retention_pass@1": round(ep_retention_pass1, 4) if ep_retention_pass1 is not None else None,
                "selection_score": round(ep_score, 4),
                "dir": ep_dir,
            })
            print(
                f"  Epoch {ep + 1} cand_select pass@1: {ep_pass1:.3f} "
                f"(select={ep_select_pass1:.3f}, retention={ep_retention_pass1 if ep_retention_pass1 is None else round(ep_retention_pass1, 3)}, "
                f"score={ep_score:.3f})"
            )
            if ep_score > best_epoch_score:
                best_epoch_score = ep_score
                best_epoch_pass1 = ep_pass1
                best_select_pass1 = ep_select_pass1
                best_retention_pass1 = ep_retention_pass1
                best_epoch_dir = ep_dir
                selected_epoch = ep + 1

    # Export the selected epoch's adapter files at out_dir root
    src_dir = best_epoch_dir if best_epoch_dir is not None else f"{out_dir}/epoch_{epochs}"
    os.makedirs(out_dir, exist_ok=True)
    for fname in os.listdir(src_dir):
        src_path = os.path.join(src_dir, fname)
        if os.path.isfile(src_path):
            shutil.copy2(src_path, os.path.join(out_dir, fname))

    if best_epoch_dir is not None:
        print(f"Cand-select best: epoch {selected_epoch} at {best_epoch_dir} (pass@1={best_epoch_pass1:.3f})")
    beat_parent = None
    if parent_cand_select_pass1 is not None:
        beat_parent = bool(best_epoch_dir is not None and best_epoch_pass1 > parent_cand_select_pass1)
    elif best_epoch_dir is not None:
        beat_parent = True

    gpu_mins = (time.time() - t0) / 60.0
    info = {
        "gpu_mins": round(gpu_mins, 3),
        "loss_history": history,
        "task_loss_history": task_history,
        "drift_history": drift_history,
        "n_encoded": len(encoded),
        "lr": lr,
        "weight_decay": weight_decay,
        "lam_base": lam_base,
        "lam_orth": 0.0,
        "peak_cuda_allocated_mb": round(train_peak_alloc_mb, 1) if train_peak_alloc_mb > 0 else None,
        "peak_cuda_reserved_mb": round(train_peak_reserved_mb, 1) if train_peak_reserved_mb > 0 else None,
        "out_dir": out_dir,
        "selected_epoch": selected_epoch,
        "best_epoch_dir": best_epoch_dir,
        "selected_epoch_score": round(best_epoch_score, 4),
        "best_cand_select_pass1": round(best_epoch_pass1, 4) if best_epoch_dir is not None else None,
        "best_select_pass1": round(best_select_pass1, 4) if best_select_pass1 is not None else None,
        "best_retention_pass1": round(best_retention_pass1, 4) if best_retention_pass1 is not None else None,
        "parent_cand_select_pass1": round(parent_cand_select_pass1, 4) if parent_cand_select_pass1 is not None else None,
        "parent_select_pass1": round(parent_select_pass1, 4) if parent_select_pass1 is not None else None,
        "parent_retention_pass1": round(parent_retention_pass1, 4) if parent_retention_pass1 is not None else None,
        "beat_parent_cand_select": beat_parent,
        "epoch_scores": epoch_scores,
        "train_mode": "dpo_kl_replay",
    }
    del peft_model
    return info


def train_orthogonal_lora(
    base_model, train_examples, archive_dirs, out_dir, epochs=EPOCHS, lr=LR,
    lam_orth=LAM_ORTH, lam_base=LAM_BASE, weight_decay=WEIGHT_DECAY, seed=SEED,
    cand_select_tasks=None, retention_tasks=None, parent_cand_select_pass1=None,
    parent_select_pass1=None, parent_retention_pass1=None,
):
    """Train a fresh O-LoRA adapter on top of a fresh frozen 4-bit base.

    Trains for `epochs` with linear warmup (10%) + cosine decay LR over the
    global optimizer-step count, saving an adapter snapshot after each epoch.
    Each epoch is scored on `cand_select_tasks` (select) and, when provided,
    `retention_tasks` (retention); the selection score subtracts any retention
    drop vs the parent. Only `lam_base * ||B @ A||_F^2` + weight decay bound
    drift from theta_0 when archive_dirs is empty (lam_orth only acts against
    prior promoted adapters). The best epoch's files are exported at out_dir
    root. beat_parent_cand_select is True iff the best epoch strictly beats
    parent_cand_select_pass1 on the full cand_select set (or no parent supplied).
    """
    t0 = time.time()
    base_model.config.use_cache = False
    gc_kwargs = {"use_reentrant": False}
    try:
        model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kwargs
        )
    except TypeError:
        model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    # Critical: load_base_model() returns eval mode, and Transformers only runs
    # checkpointed decoder layers when layer.training is True. PeftModel's wrapper
    # starts in train mode but its wrapped base stays in eval, which silently
    # disables gradient checkpointing and stores every layer activation (v2 OOM).
    # Propagate train() to every wrapped layer and verify checkpointing is active.
    peft_model.train()
    gc_layers = [m for m in peft_model.modules() if getattr(m, "gradient_checkpointing", False)]
    if not gc_layers:
        raise RuntimeError("Gradient checkpointing is not enabled on any decoder layer; refusing to train")
    if not all(m.training for m in gc_layers):
        raise RuntimeError("Gradient-checkpointed layers are not in training mode; refusing to train")
    print(
        f"  Training setup | gc_layers={len(gc_layers)} | train_mode={peft_model.training} "
        f"| CUDA allocated/reserved MB={cuda_mem_mb(0)}"
    )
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

    steps_per_epoch = max(1, math.ceil(len(encoded) / GRAD_ACCUM))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(total_steps // 10, 1)
    rng = random.Random(seed)
    global_step = 0

    best_epoch_dir = None
    best_epoch_score = -1e9
    best_epoch_pass1 = -1.0
    best_select_pass1 = None
    best_retention_pass1 = None
    selected_epoch = None
    epoch_scores = []
    history = []
    task_history = []
    drift_history = []
    train_peak_alloc_mb = 0.0
    train_peak_reserved_mb = 0.0

    for ep in range(epochs):
        ep_dir = f"{out_dir}/epoch_{ep + 1}"
        os.makedirs(ep_dir, exist_ok=True)
        if torch.cuda.is_available():
            # Reset per epoch so cand_select evaluation peaks from the previous
            # epoch cannot contaminate the training-VRAM watermark.
            torch.cuda.reset_peak_memory_stats(0)
        peft_model.train()
        rng.shuffle(encoded)
        total_loss = 0.0
        total_task_loss = 0.0
        total_drift = 0.0
        steps = 0
        cur_lr = lr
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
        optimizer.zero_grad(set_to_none=True)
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
            # Base-anchor drift penalty: active even with an empty archive (gen 1),
            # unlike lam_orth which only penalizes overlap with prior adapters.
            base_drift = lora_base_drift(peft_model) if lam_base > 0 else torch.tensor(0.0, device=DEVICE)
            cur_lr = _cosine_lr_schedule(lr, global_step, total_steps, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            raw_loss = task_loss + lam_orth * orth_loss + lam_base * base_drift
            loss = raw_loss / GRAD_ACCUM
            loss.backward()
            total_loss += float(raw_loss.detach().item())
            total_task_loss += float(task_loss.detach().item())
            total_drift += float(base_drift.detach().item())
            steps += 1
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(encoded):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            # Drop references to the previous graph/logits before the next forward.
            del out, task_loss, orth_loss, base_drift, raw_loss, loss
        # Optimizer is recreated per epoch; release its state before loading a
        # separate base model for cand_select evaluation.
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        avg_loss = total_loss / max(steps, 1)
        avg_task_loss = total_task_loss / max(steps, 1)
        avg_drift = total_drift / max(steps, 1)
        history.append(round(avg_loss, 4))
        task_history.append(round(avg_task_loss, 4))
        drift_history.append(round(avg_drift, 4))
        peak_alloc_mb, peak_reserved_mb = cuda_peak_mem_mb(0)
        train_peak_alloc_mb = max(train_peak_alloc_mb, peak_alloc_mb)
        train_peak_reserved_mb = max(train_peak_reserved_mb, peak_reserved_mb)
        print(
            f"  Epoch {ep + 1}/{epochs} | avg_loss={avg_loss:.4f} | task_loss={avg_task_loss:.4f} "
            f"| drift={avg_drift:.4f} | last_lr={cur_lr:.2e} "
            f"| CUDA MB={cuda_mem_mb(0)} | train peak MB=({peak_alloc_mb}, {peak_reserved_mb})"
        )

        # Save epoch snapshot
        peft_model.save_pretrained(ep_dir)
        print(f"  Saved epoch {ep + 1} snapshot -> {ep_dir}")

        # Evaluate on cand_select (select + retention slices) if gating enabled
        if cand_select_tasks is not None:
            jobs = {f"epoch{ep + 1}_cand_select": (cand_select_tasks, MAX_NEW_TOKENS_SOLVE)}
            if retention_tasks is not None:
                jobs[f"epoch{ep + 1}_retention"] = (retention_tasks, MAX_NEW_TOKENS_SOLVE)
            ep_eval = eval_with_adapter(ep_dir, jobs, enable_thinking=False)
            sel_res = ep_eval[f"epoch{ep + 1}_cand_select"]
            ep_select_pass1 = sel_res["pass@1"]
            ep_retention_pass1 = None
            if retention_tasks is not None:
                ret_res = ep_eval[f"epoch{ep + 1}_retention"]
                ep_retention_pass1 = ret_res["pass@1"]
                ep_pass1 = (sel_res["passed"] + ret_res["passed"]) / max(len(cand_select_tasks) + len(retention_tasks), 1)
            else:
                ep_pass1 = ep_select_pass1
            ep_score = _epoch_selection_score(ep_select_pass1, ep_retention_pass1, parent_retention_pass1)
            epoch_scores.append({
                "epoch": ep + 1,
                "pass@1": round(ep_pass1, 4),
                "select_pass@1": round(ep_select_pass1, 4),
                "retention_pass@1": round(ep_retention_pass1, 4) if ep_retention_pass1 is not None else None,
                "selection_score": round(ep_score, 4),
                "dir": ep_dir,
            })
            print(
                f"  Epoch {ep + 1} cand_select pass@1: {ep_pass1:.3f} "
                f"(select={ep_select_pass1:.3f}, retention={ep_retention_pass1 if ep_retention_pass1 is None else round(ep_retention_pass1, 3)}, "
                f"score={ep_score:.3f})"
            )
            if ep_score > best_epoch_score:
                best_epoch_score = ep_score
                best_epoch_pass1 = ep_pass1
                best_select_pass1 = ep_select_pass1
                best_retention_pass1 = ep_retention_pass1
                best_epoch_dir = ep_dir
                selected_epoch = ep + 1

    # Export the selected epoch's adapter files (not the epoch_* subdirs) at
    # out_dir root so downstream loaders see a standard adapter directory.
    src_dir = best_epoch_dir if best_epoch_dir is not None else f"{out_dir}/epoch_{epochs}"
    os.makedirs(out_dir, exist_ok=True)
    for fname in os.listdir(src_dir):
        src_path = os.path.join(src_dir, fname)
        if os.path.isfile(src_path):
            shutil.copy2(src_path, os.path.join(out_dir, fname))

    if best_epoch_dir is not None:
        print(f"Cand-select best: epoch {selected_epoch} at {best_epoch_dir} (pass@1={best_epoch_pass1:.3f})")
    beat_parent = None
    if parent_cand_select_pass1 is not None:
        beat_parent = bool(best_epoch_dir is not None and best_epoch_pass1 > parent_cand_select_pass1)
    elif best_epoch_dir is not None:
        beat_parent = True

    gpu_mins = (time.time() - t0) / 60.0
    info = {
        "gpu_mins": round(gpu_mins, 3),
        "loss_history": history,
        "task_loss_history": task_history,
        "drift_history": drift_history,
        "n_encoded": len(encoded),
        "lr": lr,
        "weight_decay": weight_decay,
        "lam_base": lam_base,
        "lam_orth": lam_orth,
        "peak_cuda_allocated_mb": round(train_peak_alloc_mb, 1) if train_peak_alloc_mb > 0 else None,
        "peak_cuda_reserved_mb": round(train_peak_reserved_mb, 1) if train_peak_reserved_mb > 0 else None,
        "out_dir": out_dir,
        "selected_epoch": selected_epoch,
        "best_epoch_dir": best_epoch_dir,
        "selected_epoch_score": round(best_epoch_score, 4),
        "best_cand_select_pass1": round(best_epoch_pass1, 4) if best_epoch_dir is not None else None,
        "best_select_pass1": round(best_select_pass1, 4) if best_select_pass1 is not None else None,
        "best_retention_pass1": round(best_retention_pass1, 4) if best_retention_pass1 is not None else None,
        "parent_cand_select_pass1": round(parent_cand_select_pass1, 4) if parent_cand_select_pass1 is not None else None,
        "parent_select_pass1": round(parent_select_pass1, 4) if parent_select_pass1 is not None else None,
        "parent_retention_pass1": round(parent_retention_pass1, 4) if parent_retention_pass1 is not None else None,
        "beat_parent_cand_select": beat_parent,
        "epoch_scores": epoch_scores,
    }
    del peft_model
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
# E0 evaluates anchor + cand_select only. It does NOT consume a promo_gate batch:
# promo_gate is reserved for fresh per-candidate paired gate queries (batches are
# sized from max(1, RUN_GENERATIONS), so every batch belongs to a generation).
e0_anchor = eval_split(base_model, SPLITS["anchor"], split_name="e0_anchor")
e0_cand_select = eval_split(base_model, SPLITS["cand_select"], split_name="e0_cand_select")

E0 = {
    "model": BASE_MODEL_ID,
    "kind": "E0_frozen_baseline",
    "split_manifest_sha256": MANIFEST["manifest_sha256"],
    "anchor": {k: v for k, v in e0_anchor.items() if k != "details"},
    "cand_select": {k: v for k, v in e0_cand_select.items() if k != "details"},
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
}
save_json_atomic(f"{ROOT}/logs/e0_results.json", E0)
save_json_atomic(f"{ROOT}/results/e0_anchor_details.json", e0_anchor)
save_json_atomic(f"{ROOT}/results/e0_cand_select_details.json", e0_cand_select)
print(
    f"E0 SUMMARY | Anchor pass@1: {e0_anchor['pass@1']:.3f} ({e0_anchor['passed']}/{e0_anchor['n']}) "
    f"| Cand-select pass@1: {e0_cand_select['pass@1']:.3f} ({e0_cand_select['passed']}/{e0_cand_select['n']})"
)
print("Saved E0 results to", f"{ROOT}/logs/e0_results.json")

# Free the base model before the governed loop; each phase reloads a fresh copy
# so the frozen kernel is never mutated across generations.
del base_model
clear_cuda_cache()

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
            "completion": f"```python\n{reference_solution(t)}\n```",
            "weight": 0.8,
            "source": "external_anchor_replay",
            "task_id": t["task_id"],
        }
        for t in SPLITS["dev_diag"]
    ]
    random.Random(SEED).shuffle(REPLAY_POOL)
    # Mined-artifact cache: persist Stage A/B/C outputs so O-LoRA hyperparameter
    # sweeps (lr, lam_base, replay, r) can skip the multi-hour mining phase.
    CACHE_DIRS = [f"{ROOT}/cache", "/kaggle/input/tinyrsi-mine-cache"]
    os.makedirs(CACHE_DIRS[0], exist_ok=True)
    MINED_CACHE_REUSE = os.environ.get("TINYRSI_REUSE_MINE_CACHE", "1") != "0"

    for gen in range(1, RUN_GENERATIONS + 1):
        print(f"\n==================== GENERATION {gen} ====================")
        action = controller.select()
        k_roll = 4 if action == "FISHER_REPAIR_OLORA" else 8
        print(f"Meta-Controller selected: {action} (k_rollouts={k_roll})")

        # ---- Diagnose / mine on full dev_diag using current best model ----
        # Mine all 200 dev_diag tasks with two-stage asymmetric filtering.
        # Load one replica per visible GPU (T4 x2) and shard Stage A/B/C prompts.
        dev_batch = SPLITS["dev_diag"]
        parent_dir = archive_dirs[-1] if archive_dirs else None
        cached_mine = None
        if MINED_CACHE_REUSE:
            cached_mine = load_mine_cache(CACHE_DIRS, gen, k_roll, MANIFEST["manifest_sha256"])
        mine_cache_source = None
        if cached_mine is not None:
            synth_examples = cached_mine["synth_examples"]
            fast_replay_all = cached_mine["fast_replay_examples"]
            stats = cached_mine["stats"]
            mine_mins = cached_mine["mine_mins"]
            mining_info = cached_mine["mining_info"]
            mine_cache_source = cached_mine["source_path"]
            print(
                f"Mine cache HIT ({mine_cache_source}): {len(synth_examples)} synth, "
                f"{len(fast_replay_all)} on-policy replay | mine_mins=0.0"
            )
        else:
            mining_models = []
            try:
                for _dev_idx in range(torch.cuda.device_count()):
                    mining_models.append(load_adapter_model(_dev_idx, parent_dir))
                print(f"Mining replicas: {len(mining_models)} GPU(s) | parent_adapter={parent_dir}")
                synth_examples, stats, mine_mins, mining_info = mine_asymmetric_frontier(
                    mining_models, dev_batch, k_rollouts=k_roll
                )
            finally:
                mining_models.clear()
                del mining_models
                clear_cuda_cache()
            fast_replay_all = mining_info.pop("fast_replay_examples", [])
            # Networked mining is done: persist the raw artifacts before training.
            mine_cache_path = save_mine_cache(
                CACHE_DIRS[0], gen, synth_examples, fast_replay_all, stats, mine_mins,
                mining_info, k_roll, MANIFEST["manifest_sha256"],
            )
            print(f"Mine cache saved: {mine_cache_path}")
        mining_info = dict(mining_info)
        mining_info["n_fast_replay"] = len(fast_replay_all)
        print(
            "Discovery stats:", stats,
            f"| synth examples: {len(synth_examples)} | on-policy replay available: {len(fast_replay_all)} "
            f"| mining: {mine_mins:.2f} min | replicas: {mining_info.get('n_models')} "
            f"| cache={'hit' if mine_cache_source else 'miss'}"
        )
        for ex in synth_examples:
            experiences_log.append({"gen": gen, "source": ex["source"], "prompt": ex["prompt"], "completion": ex["completion"]})

        if len(synth_examples) < 3:
            print("Insufficient frontier signal; skipping training and penalizing compute.")
            controller.update(action, REJECT_REWARD_PER_MIN)
            ledger.append({
                "gen": gen, "action": action, "k_rollouts": k_roll, "stats": stats,
                "n_synth": len(synth_examples), "promoted": False, "skipped": True,
                "mine_mins": round(mine_mins, 3),
                "mine_cache_source": mine_cache_source,
            })
            save_json_atomic(f"{ROOT}/logs/ledger.json", ledger)
            continue

        # ---- DPO + KL-Replay cached Arm A: build preference pairs + anchor pool ----
        # Stage A already ran greedy on all dev_diag; synth_examples are tasks that
        # failed Stage A but were solved by thinking/repair. We now generate y^-_greedy
        # on-the-fly (~30s on T4) for the exact same prompts to get on-policy
        # (x, y+_think, y-_greedy) preference pairs.
        synth_prompts = [ex["prompt"] for ex in synth_examples]
        neg_model = load_base_model()
        try:
            y_neg_raw = generate_prompts_sharded(
                [neg_model], synth_prompts, batch_size=8,
                max_new_tokens=MAX_NEW_TOKENS_SOLVE, temperature=0.0, enable_thinking=False,
            )
        finally:
            del neg_model
            clear_cuda_cache()

        # Build DPO preference pairs: (prompt, y+, y-) with AST normalization
        dpo_pairs = []
        skipped_same = 0
        for ex, y_neg_text in zip(synth_examples, y_neg_raw):
            y_pos_raw = ex["completion"]
            y_neg_code = extract_python_code(y_neg_text)
            if not y_neg_code:
                continue
            # AST-normalize both sides for uniform format
            try:
                y_pos_norm = ast_normalize_code(y_pos_raw)
                y_neg_norm = ast_normalize_code(y_neg_code)
            except SyntaxError:
                # y_neg has a syntax error; keep raw extracted code (don't crash normalizer)
                y_pos_norm = ast_normalize_code(y_pos_raw)
                y_neg_norm = f"```python\n{y_neg_code}\n```"
            if y_pos_norm.strip() == y_neg_norm.strip():
                skipped_same += 1
                continue
            dpo_pairs.append({
                "prompt": ex["prompt"],
                "y+": y_pos_norm,
                "y-": y_neg_norm,
                "weight": float(ex.get("weight", 1.0)),
                "task_id": ex["task_id"],
            })
        print(
            f"DPO pairs: {len(dpo_pairs)} (skipped {skipped_same} where greedy==win) "
            f"from {len(synth_examples)} synth examples"
        )
        if not dpo_pairs:
            print("No DPO pairs; skipping training.")
            controller.update(action, REJECT_REWARD_PER_MIN)
            ledger.append({
                "gen": gen, "action": action, "k_rollouts": k_roll, "stats": stats,
                "n_synth": len(synth_examples), "n_replay": 0,
                "n_external_replay": 0, "n_on_policy_replay": 0,
                "synthetic_ratio": 0.0, "external_ratio": 0.0,
                "human_external_ratio": 0.0, "distinct_ratio": 0.0,
                "mine_mins": round(mine_mins, 3), "mine_cache_source": mine_cache_source,
                "train_mins": 0.0, "gate_mins": 0.0, "total_mins": round(mine_mins, 3),
                "cand_select": {"gate_enabled": CAND_SELECT_GATE, "beat_parent": False},
                "promo_gate_skipped": True, "promoted": False,
                "train_loss_history": [], "train_task_loss_history": [],
                "train_drift_history": [],
                "adapter_dir": cand_dir if 'cand_dir' in dir() else None,
                "controller": {
                    "counts": dict(controller.counts),
                    "values": {k: round(v, 6) for k, v in controller.values.items()},
                },
            })
            save_json_atomic(f"{ROOT}/logs/ledger.json", ledger)
            continue

        # ---- KL-Replay anchor pool: 40 on_policy_fast_replay + 35 human_external ----
        # human_external_ratio = 35 / (37 + 40 + 35) = 0.3125 >= 0.30 (strict G5)
        # synthetic_ratio = 37 / 112 = 0.330 <= 0.70 (G4)
        on_policy_sample = random.Random(seed + gen).sample(
            fast_replay_all, min(len(fast_replay_all), 40)
        )
        human_external_sample = random.Random(seed + gen + 100).sample(
            REPLAY_POOL, min(len(REPLAY_POOL), 35)
        )
        kl_replay_examples = []
        for ex in on_policy_sample:
            try:
                kl_replay_examples.append({
                    "prompt": ex["prompt"],
                    "completion": ast_normalize_code(ex["completion"]),
                    "weight": float(ex.get("weight", 0.8)),
                    "source": ex["source"],
                    "task_id": ex["task_id"],
                })
            except SyntaxError:
                continue
        for ex in human_external_sample:
            try:
                kl_replay_examples.append({
                    "prompt": ex["prompt"],
                    "completion": ast_normalize_code(ex["completion"]),
                    "weight": float(ex.get("weight", 0.8)),
                    "source": ex["source"],
                    "task_id": ex["task_id"],
                })
            except SyntaxError:
                continue

        n_synth = len(dpo_pairs)
        n_kl_replay = len(kl_replay_examples)
        n_human_external = len(human_external_sample)
        total_train = n_synth + n_kl_replay
        synthetic_ratio = n_synth / max(total_train, 1)
        human_external_ratio = n_human_external / max(total_train, 1)
        print(
            f"KL-Replay pool: {n_kl_replay} (on_policy={len(on_policy_sample)}, "
            f"human_external={n_human_external}) | "
            f"synthetic_ratio={synthetic_ratio:.3f} human_external_ratio={human_external_ratio:.3f}"
        )

        # Strict G5: human_external_ratio >= 0.30 (counting only canonical human data)
        if synthetic_ratio > SYNTHETIC_CAP or human_external_ratio < EXTERNAL_MIN:
            print(
                f"Data mix violates G4/G5: synth={synthetic_ratio:.3f}, "
                f"human_external={human_external_ratio:.3f}; skipping training."
            )
            controller.update(action, REJECT_REWARD_PER_MIN)
            ledger.append({
                "gen": gen, "action": action, "k_rollouts": k_roll, "stats": stats,
                "n_synth": n_synth, "n_replay": n_kl_replay,
                "n_external_replay": n_human_external,
                "n_on_policy_replay": len(on_policy_sample),
                "synthetic_ratio": round(synthetic_ratio, 4),
                "external_ratio": round((n_kl_replay) / max(total_train, 1), 4),
                "human_external_ratio": round(human_external_ratio, 4),
                "distinct_ratio": 1.0,
                "mine_mins": round(mine_mins, 3), "mine_cache_source": mine_cache_source,
                "train_mins": 0.0, "gate_mins": 0.0, "total_mins": round(mine_mins, 3),
                "cand_select": {"gate_enabled": CAND_SELECT_GATE, "beat_parent": False},
                "promo_gate_skipped": True, "promoted": False,
                "train_loss_history": [], "train_task_loss_history": [],
                "train_drift_history": [],
                "adapter_dir": None,
                "controller": {
                    "counts": dict(controller.counts),
                    "values": {k: round(v, 6) for k, v in controller.values.items()},
                },
            })
            save_json_atomic(f"{ROOT}/logs/ledger.json", ledger)
            continue

        # ---- Precompute DPO reference data (one inference-mode pass, disable_adapter) ----
        train_base = load_base_model()
        try:
            ref_logps, kl_ref_data = precompute_dpo_ref_data(
                train_base, tokenizer, dpo_pairs, kl_replay_examples
            )
        finally:
            del train_base
            clear_cuda_cache()
        print(f"Precomputed ref_logps: {len(ref_logps)} DPO pairs, kl_ref_data: {len(kl_ref_data)} replay examples")

        # ---- Train fresh DPO + KL-Replay candidate on a fresh frozen base ----
        cand_dir = f"{ROOT}/adapters/gen_{gen}"
        train_base = load_base_model()
        try:
            train_info = train_dpo_kl_replay_lora(
                train_base, tokenizer, dpo_pairs, kl_replay_examples, ref_logps, kl_ref_data,
                archive_dirs, cand_dir, epochs=3, lr=LR_DPO,
                weight_decay=WEIGHT_DECAY, lam_base=LAM_BASE_DPO, seed=SEED + gen,
                cand_select_tasks=select_tasks, retention_tasks=retain_tasks,
                parent_cand_select_pass1=parent_cand_select_pass1,
                parent_select_pass1=parent_select_pass1,
                parent_retention_pass1=parent_retention_pass1,
            )
        finally:
            del train_base
            clear_cuda_cache()
        train_mins = train_info["gpu_mins"]
        print(f"Trained DPO candidate adapter in {train_mins:.2f} min -> {cand_dir}")
        cand_select_best_pass1 = train_info.get("best_cand_select_pass1")
        cand_select_beat_parent = train_info.get("beat_parent_cand_select")
        save_json_atomic(f"{ROOT}/logs/gen{gen}_train_info.json", train_info)

        # ---- Cand-select gate: only spend promo_gate if the best epoch beat parent ----
        if CAND_SELECT_GATE and not cand_select_beat_parent:
            print(
                f"Cand-select gate blocked promo_gate: best epoch cand_select={cand_select_best_pass1} "
                f"did not beat parent={parent_cand_select_pass1:.3f} (spent {train_mins:.2f} min on training)"
            )
            total_mins = mine_mins + train_mins
            controller.update(action, REJECT_REWARD_PER_MIN * total_mins)
            ledger.append({
                "gen": gen,
                "action": action,
                "k_rollouts": k_roll,
                "stats": stats,
                "n_synth": n_synth,
                "n_replay": n_replay,
                "n_external_replay": mix["n_external_replay"],
                "n_on_policy_replay": mix["n_on_policy_replay"],
                "synthetic_ratio": round(synthetic_ratio, 4),
                "external_ratio": round(external_ratio, 4),
                "human_external_ratio": round(human_external_ratio, 4),
                "distinct_ratio": round(distinct_ratio, 4),
                "mine_mins": round(mine_mins, 3),
                "mine_cache_source": mine_cache_source,
                "train_mins": round(train_mins, 3),
                "gate_mins": 0.0,
                "total_mins": round(total_mins, 3),
                "cand_select": {
                    "parent_pass1": round(parent_cand_select_pass1, 4),
                    "parent_select_pass1": round(parent_select_pass1, 4),
                    "parent_retention_pass1": round(parent_retention_pass1, 4),
                    "best_pass1": round(cand_select_best_pass1, 4),
                    "best_select_pass1": train_info.get("best_select_pass1"),
                    "best_retention_pass1": train_info.get("best_retention_pass1"),
                    "best_epoch_dir": train_info.get("best_epoch_dir"),
                    "selected_epoch": train_info.get("selected_epoch"),
                    "epoch_scores": train_info.get("epoch_scores", []),
                    "gate_enabled": CAND_SELECT_GATE,
                    "beat_parent": False,
                },
                "promo_gate_skipped": True,
                "promoted": False,
                "train_loss_history": train_info["loss_history"],
                "train_task_loss_history": train_info.get("task_loss_history", []),
                "train_drift_history": train_info.get("drift_history", []),
                "adapter_dir": cand_dir,
                "controller": {
                    "counts": dict(controller.counts),
                    "values": {k: round(v, 6) for k, v in controller.values.items()},
                },
            })
            save_json_atomic(f"{ROOT}/logs/ledger.json", ledger)
            with open(f"{ROOT}/logs/experiences.jsonl", "w") as f:
                for row in experiences_log:
                    f.write(json.dumps(row, default=str) + "\n")
            continue

        # ---- Independent gate: fresh paired promo batch + anchor non-regression ----
        # Batches are 0-indexed and all belong to generations (E0 consumes none).
        gate_start, gate_end = promo_batch_range(gen - 1)
        gate_batch = SPLITS["promo_gate"][gate_start:gate_end]
        assert len(gate_batch) == PROMO_BATCH_SIZES[gen - 1], f"promo batch {gen} short: {len(gate_batch)}"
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
            "n_replay": n_replay,
            "n_external_replay": mix["n_external_replay"],
            "n_on_policy_replay": mix["n_on_policy_replay"],
            "synthetic_ratio": round(synthetic_ratio, 4),
            "external_ratio": round(external_ratio, 4),
            "human_external_ratio": round(human_external_ratio, 4),
            "distinct_ratio": round(distinct_ratio, 4),
            "mine_mins": round(mine_mins, 3),
            "mine_cache_source": mine_cache_source,
            "train_mins": round(train_mins, 3),
            "gate_mins": round(gate_mins, 3),
            "total_mins": round(total_mins, 3),
            "gate": {
                "batch_index": gen - 1,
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
                "parent_select_pass1": round(parent_select_pass1, 4),
                "parent_retention_pass1": round(parent_retention_pass1, 4),
                "best_pass1": round(cand_select_best_pass1, 4),
                "best_select_pass1": train_info.get("best_select_pass1"),
                "best_retention_pass1": train_info.get("best_retention_pass1"),
                "best_epoch_dir": train_info.get("best_epoch_dir"),
                "selected_epoch": train_info.get("selected_epoch"),
                "epoch_scores": train_info.get("epoch_scores", []),
                "gate_enabled": CAND_SELECT_GATE,
                "beat_parent": True,
            },
            "promoted": promoted,
            "train_loss_history": train_info["loss_history"],
            "train_task_loss_history": train_info.get("task_loss_history", []),
            "train_drift_history": train_info.get("drift_history", []),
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
print(f"E0 cand_select pass@1: {E0['cand_select']['pass@1']:.3f} ({E0['cand_select']['passed']}/{E0['cand_select']['n']})")
if os.path.exists(f"{ROOT}/logs/ledger.json"):
    with open(f"{ROOT}/logs/ledger.json") as f:
        _ledger = json.load(f)
    for row in _ledger:
        g = row.get("gate", {})
        if row.get("promo_gate_skipped") or not g:
            cs = row.get("cand_select", {})
            print(
                f"gen {row['gen']} | {row['action']} | promo_gate skipped | "
                f"cand_select {cs.get('parent_pass1', float('nan'))} -> {cs.get('best_pass1', float('nan'))} | "
                f"promoted={row.get('promoted')}"
            )
            continue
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
