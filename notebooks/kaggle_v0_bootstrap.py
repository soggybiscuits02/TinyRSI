# TinyRSI v0 — Kaggle Bootstrap (E0 -> E3)
# =============================================================================
# Run on Kaggle: Accelerator = GPU T4 x2 (or P100), Internet = On.
# Run cells in order. Each cell is delimited by the banner comments below.
# Domain: Algorithmic Python Synthesis & Repair (MBPP sanitized, 4-tier splits).
# Hardware: FP16 + SDPA only (sm_75/sm_60: NO BF16, NO FlashAttention-2).
# See docs/kaggle_guide.md for the full hardware envelope.
# =============================================================================

# %% Cell 1: Environment Setup & Kaggle Hardware Verification
# !pip install -q -U "transformers>=4.51.0" "peft>=0.14.0" "bitsandbytes>=0.45.0" "accelerate>=1.3.0" "datasets>=3.2.0"

import os, torch, platform
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available(), "Device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | CC: {props.major}.{props.minor}")

ROOT = "/kaggle/working/tinyrsi_v0"
for sub in ["splits", "adapters", "archive", "logs"]:
    os.makedirs(f"{ROOT}/{sub}", exist_ok=True)
print("Workspace ready at:", ROOT)

# %% Cell 2: Immutable Governance, 4-Tier Zero-Leakage Splits & Sandboxed Oracle
# Plane 3: the model never sees promo_gate or sealed_final during generation/training.

import json, random, hashlib, multiprocessing, traceback, time
from datasets import load_dataset

def build_splits(seed=42):
    split_path = f"{ROOT}/splits/mbpp_4tier.json"
    if os.path.exists(split_path):
        with open(split_path) as f:
            return json.load(f)
    ds = load_dataset("mbpp", "sanitized", split="test")
    items = [{
        "task_id": f"mbpp_{row['task_id']}",
        "prompt": row["prompt"],
        "test_imports": row.get("test_imports", []),
        "test_list": row["test_list"],
        "reference_code": row["code"],
    } for row in ds]
    rng = random.Random(seed)
    rng.shuffle(items)
    val_ds = load_dataset("mbpp", "sanitized", split="validation")
    train_ds = load_dataset("mbpp", "sanitized", split="train")
    def fmt(d):
        return [{
            "task_id": f"mbpp_{r['task_id']}",
            "prompt": r["prompt"],
            "test_imports": r.get("test_imports", []),
            "test_list": r["test_list"],
            "reference_code": r["code"],
        } for r in d]
    splits = {
        "dev_diag": fmt(train_ds),       # Visible to evolution engine
        "cand_select": fmt(val_ds),      # Rank candidates inside a generation
        "promo_gate": items[:130],       # Blind promotion gate
        "sealed_final": items[130:],     # Untouched until run ends
        "anchor": fmt(val_ds)[:25],      # Foundational non-regression anchor
    }
    with open(split_path, "w") as f:
        json.dump(splits, f, indent=2)
    print({k: len(v) for k, v in splits.items()})
    return splits

SPLITS = build_splits()

def _exec_worker(code_str, test_imports, test_list, q):
    try:
        ns = {}
        setup = "\n".join(test_imports) if test_imports else ""
        full_src = f"{setup}\n{code_str}\n" + "\n".join(test_list)
        exec(compile(full_src, "<sandbox>", "exec"), ns, ns)
        q.put((True, "PASS"))
    except Exception as e:
        q.put((False, f"{type(e).__name__}: {e}"))

def verify_python(code_str, test_imports, test_list, timeout_s=3.0):
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_exec_worker, args=(code_str, test_imports, test_list, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return False, "TimeoutError: exceeded execution limit"
    if not q.empty():
        return q.get()
    return False, "RuntimeError: process exited without result"

def extract_python_code(text):
    if "```python" in text:
        return text.split("```python")[-1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[-1].split("```")[0].strip()
    return text.strip()

# %% Cell 3: Load 4-Bit Base Kernel + O-LoRA Trainer (Kaggle T4/P100 Safe)
# Breakthrough 2: frozen 4B base + orthogonal-regularized LoRA updates.

import gc, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training

BASE_MODEL_ID = "Qwen/Qwen3-4B"
# Alternative for faster code iteration: "Qwen/Qwen2.5-Coder-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,  # Critical for Kaggle T4 (sm_75) / P100
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def load_base_model():
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        attn_implementation="sdpa",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model.config.use_cache = True
    return model

base_model = load_base_model()
print("Loaded:", BASE_MODEL_ID, "| Memory MB:", round(torch.cuda.memory_allocated(0) / 1e6, 1))

# %% Cell 4: Core RSI Operators (Fisher Frontier, CE-SCoRe Repair, O-LoRA, Meta-Bandit)

import math, numpy as np

@torch.inference_mode()
def generate_batch(model, prompts, max_new_tokens=512, temperature=0.7, top_p=0.95):
    model.eval()
    tokenizer.padding_side = "left"
    formatted = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(txt)
    inputs = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda:0")
    do_sample = temperature > 0.0
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_tokens = out[:, inputs["input_ids"].shape[1]:]
    return tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

SOLVE_TEMPLATE = """Write a clean, self-contained Python function solving this problem.
Return ONLY the Python code inside a ```python``` block.

Problem:
{prompt}
{hint_tests}"""

REPAIR_TEMPLATE = """Your previous Python solution failed verification.
Problem:
{prompt}

Previous attempt:
```python
{bad_code}
```
Execution error / failing test:
{error}

Diagnose the bug briefly and write the corrected Python code inside a python block."""

def make_solve_prompt(task):
    hint = f"\nExpected function call example:\n{task['test_list'][0]}" if task["test_list"] else ""
    return SOLVE_TEMPLATE.format(prompt=task["prompt"], hint_tests=hint)

def eval_split(model, tasks, batch_size=8):
    prompts = [make_solve_prompt(t) for t in tasks]
    preds = []
    for i in range(0, len(prompts), batch_size):
        preds.extend(generate_batch(model, prompts[i:i+batch_size], temperature=0.0, max_new_tokens=512))
    passed = 0
    details = []
    for task, raw in zip(tasks, preds):
        code = extract_python_code(raw)
        ok, err = verify_python(code, task["test_imports"], task["test_list"])
        passed += int(ok)
        details.append({"task_id": task["task_id"], "ok": ok, "code": code, "err": err})
    return passed / max(len(tasks), 1), details

def mine_frontier_and_repair(model, tasks, k_rollouts=4, batch_size=8):
    """Finds ZPD tasks (0 < p < 1) via Fisher variance p*(1-p); CE-SCoRe repair on failures."""
    t0 = time.time()
    rollout_results = {t["task_id"]: [] for t in tasks}
    for _ in range(k_rollouts):
        prompts = [make_solve_prompt(t) for t in tasks]
        outs = []
        for i in range(0, len(prompts), batch_size):
            outs.extend(generate_batch(model, prompts[i:i+batch_size], temperature=0.7, max_new_tokens=512))
        for t, raw in zip(tasks, outs):
            code = extract_python_code(raw)
            ok, err = verify_python(code, t["test_imports"], t["test_list"])
            rollout_results[t["task_id"]].append({"code": code, "ok": ok, "err": err})
    train_examples = []
    repair_queue = []
    stats = {"solved_all": 0, "frontier": 0, "unsolved": 0, "repaired": 0}
    for t in tasks:
        res = rollout_results[t["task_id"]]
        p_hat = sum(r["ok"] for r in res) / len(res)
        fisher_w = p_hat * (1.0 - p_hat)
        if p_hat == 1.0:
            stats["solved_all"] += 1
            continue
        elif p_hat > 0.0:
            stats["frontier"] += 1
            wins = [r for r in res if r["ok"]]
            losses = [r for r in res if not r["ok"]]
            train_examples.append({
                "prompt": make_solve_prompt(t),
                "completion": f"```python\n{wins[0]['code']}\n```",
                "weight": 1.0 + 4.0 * fisher_w,
                "source": "frontier_win",
            })
            if losses:
                repair_queue.append((t, losses[0]))
        else:
            stats["unsolved"] += 1
            repair_queue.append((t, res[0]))
    if repair_queue:
        rep_prompts = [
            REPAIR_TEMPLATE.format(prompt=t["prompt"], bad_code=loss["code"], error=loss["err"])
            for t, loss in repair_queue
        ]
        rep_outs = []
        for i in range(0, len(rep_prompts), batch_size):
            rep_outs.extend(generate_batch(model, rep_prompts[i:i+batch_size], temperature=0.6, max_new_tokens=640))
        for (t, loss), rep_prompt, rep_raw in zip(repair_queue, rep_prompts, rep_outs):
            fixed_code = extract_python_code(rep_raw)
            ok, _ = verify_python(fixed_code, t["test_imports"], t["test_list"])
            if ok:
                stats["repaired"] += 1
                train_examples.append({
                    "prompt": make_solve_prompt(t),
                    "completion": f"```python\n{fixed_code}\n```",
                    "weight": 1.5,
                    "source": "repaired_amortized",
                })
                train_examples.append({
                    "prompt": rep_prompt,
                    "completion": rep_raw,
                    "weight": 1.0,
                    "source": "repaired_trace",
                })
    gpu_mins = (time.time() - t0) / 60.0
    return train_examples, stats, gpu_mins

def collect_prior_lora_A(archive_dirs):
    prior_A = {}
    for d in archive_dirs:
        w_path = os.path.join(d, "adapter_model.safetensors")
        if os.path.exists(w_path):
            from safetensors.torch import load_file
            sd = load_file(w_path, device="cuda:0")
            for k, v in sd.items():
                if "lora_A" in k:
                    prior_A.setdefault(k, []).append(v.detach().float())
    return prior_A

def train_orthogonal_lora(base_model, train_examples, archive_dirs, out_dir, epochs=2, lr=1.5e-4, lam_orth=0.05):
    t0 = time.time()
    base_model.config.use_cache = False
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=8, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    prior_A = collect_prior_lora_A(archive_dirs)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)
    encoded = []
    for ex in train_examples:
        p_msgs = [{"role": "user", "content": ex["prompt"]}]
        try:
            p_txt = tokenizer.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_txt = tokenizer.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
        full_txt = p_txt + ex["completion"] + tokenizer.eos_token
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_txt, truncation=True, max_length=1536, add_special_tokens=False)["input_ids"]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)):]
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
            orth_loss = torch.tensor(0.0, device="cuda:0")
            if prior_A and lam_orth > 0:
                for name, param in peft_model.named_parameters():
                    if "lora_A" in name:
                        for pk, plist in prior_A.items():
                            if pk.split("lora_A")[0].split(".")[-2] in name:
                                for A_prev in plist:
                                    if A_prev.shape[1] == param.shape[1]:
                                        prod = torch.matmul(A_prev, param.float().t())
                                        orth_loss = orth_loss + torch.sum(prod ** 2)
            loss = (task_loss + lam_orth * orth_loss) / 4.0
            loss.backward()
            total_loss += loss.item()
            if (step + 1) % 4 == 0 or (step + 1) == len(encoded):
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

class MetaControllerUCB:
    def __init__(self, actions):
        self.actions = actions
        self.counts = {a: 0 for a in actions}
        self.values = {a: 0.0 for a in actions}
        self.total = 0
    def select(self):
        for a in self.actions:
            if self.counts[a] == 0:
                return a
        ucb = {a: self.values[a] + 0.5 * math.sqrt(math.log(self.total + 1) / self.counts[a]) for a in self.actions}
        return max(ucb, key=ucb.get)
    def update(self, action, reward_per_min):
        self.total += 1
        self.counts[action] += 1
        n = self.counts[action]
        self.values[action] += (reward_per_min - self.values[action]) / n

# %% Cell 5: Run E0 (Baseline) + Governed TinyRSI Loop (Generations 1-3)
# Diagnose -> Frontier Mine & Repair -> O-LoRA Train -> Promotion Gate -> Rollback/Promote -> Meta-Update

print("=== E0: Evaluating Frozen Base Model ===")
anchor_base, _ = eval_split(base_model, SPLITS["anchor"])
promo_base, _ = eval_split(base_model, SPLITS["promo_gate"][:60])
print(f"E0 Baseline | Anchor Pass@1: {anchor_base:.3f} | PromoGate Pass@1: {promo_base:.3f}")

archive_dirs = []
best_promo = promo_base
best_anchor = anchor_base
controller = MetaControllerUCB(actions=["FISHER_REPAIR_OLORA", "DEEP_K8_REPAIR_OLORA"])
ledger = []

REPLAY_POOL = [{
    "prompt": make_solve_prompt(t),
    "completion": f"```python\n{t['reference_code']}\n```",
    "weight": 0.8,
    "source": "external_anchor_replay",
} for t in SPLITS["dev_diag"][:15]]

for gen in range(1, 4):
    print(f"\n==================== GENERATION {gen} ====================")
    action = controller.select()
    k_roll = 4 if action == "FISHER_REPAIR_OLORA" else 8
    print(f"Meta-Controller selected: {action} (k_rollouts={k_roll})")
    active_model = base_model
    if archive_dirs:
        active_model = PeftModel.from_pretrained(base_model, archive_dirs[-1])
    dev_batch = SPLITS["dev_diag"][(gen-1)*25 : gen*25]
    synth_examples, stats, mine_mins = mine_frontier_and_repair(active_model, dev_batch, k_rollouts=k_roll)
    print("Discovery stats:", stats, f"| mined={len(synth_examples)} examples in {mine_mins:.2f}m")
    if archive_dirs:
        active_model = active_model.unload()
        gc.collect()
    if len(synth_examples) < 3:
        print("Insufficient frontier signal; skipping training and penalizing compute.")
        controller.update(action, -0.01)
        continue
    n_replay = max(3, int(len(synth_examples) * 0.45))
    train_set = synth_examples + random.sample(REPLAY_POOL, min(n_replay, len(REPLAY_POOL)))
    cand_dir = f"{ROOT}/adapters/gen_{gen}"
    train_mins = train_orthogonal_lora(base_model, train_set, archive_dirs, cand_dir, epochs=2)
    total_mins = mine_mins + train_mins
    cand_model = PeftModel.from_pretrained(base_model, cand_dir)
    cand_anchor, _ = eval_split(cand_model, SPLITS["anchor"])
    cand_promo, _ = eval_split(cand_model, SPLITS["promo_gate"][:60])
    cand_model = cand_model.unload()
    gc.collect()
    delta_promo = cand_promo - best_promo
    anchor_ok = cand_anchor >= (best_anchor - 0.04)
    promoted = (delta_promo > 0.0) and anchor_ok
    print(f"Gate Result | Promo: {best_promo:.3f} -> {cand_promo:.3f} (d={delta_promo:+.3f}) "
          f"| Anchor: {best_anchor:.3f} -> {cand_anchor:.3f} | Promoted={promoted}")
    if promoted:
        archive_dirs.append(cand_dir)
        best_promo = cand_promo
        best_anchor = cand_anchor
        efficiency = delta_promo / max(total_mins, 0.1)
    else:
        efficiency = -0.005 * total_mins
    controller.update(action, efficiency)
    ledger.append({
        "gen": gen, "action": action, "stats": stats,
        "promo": cand_promo, "anchor": cand_anchor,
        "promoted": promoted, "mins": round(total_mins, 2)
    })
    with open(f"{ROOT}/logs/ledger.json", "w") as f:
        json.dump(ledger, f, indent=2)

print("\nFinal Ledger:", json.dumps(ledger, indent=2))
# What to watch: discovery yield (20-40%?), amortization gain (promo d>0?),
# anchor stability (+/-2-4%?), compute efficiency (k=8 vs k=4 dR/GPU-min).
# Paste back E0 + ledger.json to diagnose the bottleneck and wire Phase 2.
