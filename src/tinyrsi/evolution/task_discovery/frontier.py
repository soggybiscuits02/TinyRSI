"""Fisher frontier mining + CE-SCoRe repair (Breakthrough 3).

Selects tasks at p ~= 0.5 (max Fisher information p(1-p)), drops p=1/p=0 tasks
from gradient updates, and spends search/repair compute only on the frontier.
See docs/mathematics.md §3 and docs/proofs.md P1.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Tuple


def fisher_utility(p_hat: float, sim_to_archive: float = 0.0) -> float:
    """U(x) = p(1-p) * (1 - sim(x, archive))."""
    return p_hat * (1.0 - p_hat) * (1.0 - sim_to_archive)


def success_weight(p_hat: float) -> float:
    """Training weight for a verified success: 1 + 4p(1-p), peaking at p=0.5."""
    return 1.0 + 4.0 * p_hat * (1.0 - p_hat)


def classify_task(p_hat: float) -> str:
    """Bucket a task by estimated success rate."""
    if p_hat == 1.0:
        return "solved_all"
    if p_hat > 0.0:
        return "frontier"
    return "unsolved"


def mine_frontier_and_repair(
    generate_batch: Callable[..., List[str]],
    verify: Callable[..., Tuple[bool, str]],
    make_solve_prompt: Callable[[Dict[str, Any]], str],
    repair_template: str,
    tasks: List[Dict[str, Any]],
    extract_code: Callable[[str], str],
    k_rollouts: int = 4,
    batch_size: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], float]:
    """Mine frontier tasks and run on-policy counterexample repair.

    Returns (train_examples, stats, gpu_minutes). Full Kaggle implementation
    lives in notebooks/kaggle_v0_bootstrap.py (Cell 4); this module is the
    importable, testable core.
    """
    t0 = time.time()
    rollout_results: Dict[str, List[Dict[str, Any]]] = {t["task_id"]: [] for t in tasks}

    for _ in range(k_rollouts):
        prompts = [make_solve_prompt(t) for t in tasks]
        outs: List[str] = []
        for i in range(0, len(prompts), batch_size):
            outs.extend(generate_batch(prompts[i : i + batch_size], temperature=0.7))
        for t, raw in zip(tasks, outs):
            code = extract_code(raw)
            ok, err = verify(code, t["test_imports"], t["test_list"])
            rollout_results[t["task_id"]].append({"code": code, "ok": ok, "err": err})

    train_examples: List[Dict[str, Any]] = []
    repair_queue: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    stats = {"solved_all": 0, "frontier": 0, "unsolved": 0, "repaired": 0}

    for t in tasks:
        res = rollout_results[t["task_id"]]
        p_hat = sum(r["ok"] for r in res) / len(res)
        bucket = classify_task(p_hat)
        stats[bucket] += 1
        if bucket == "solved_all":
            continue  # zero gradient signal; skip (or keep 1 low-weight replay)
        if bucket == "frontier":
            wins = [r for r in res if r["ok"]]
            losses = [r for r in res if not r["ok"]]
            train_examples.append(
                {
                    "prompt": make_solve_prompt(t),
                    "completion": f"```python\n{wins[0]['code']}\n```",
                    "weight": success_weight(p_hat),
                    "source": "frontier_win",
                }
            )
            if losses:
                repair_queue.append((t, losses[0]))
        else:  # unsolved — attempt repair to unlock the task
            repair_queue.append((t, res[0]))

    if repair_queue:
        rep_prompts = [
            repair_template.format(prompt=t["prompt"], bad_code=loss["code"], error=loss["err"])
            for t, loss in repair_queue
        ]
        rep_outs: List[str] = []
        for i in range(0, len(rep_prompts), batch_size):
            rep_outs.extend(generate_batch(rep_prompts[i : i + batch_size], temperature=0.6))
        for (t, _loss), rep_prompt, rep_raw in zip(repair_queue, rep_prompts, rep_outs):
            fixed_code = extract_code(rep_raw)
            ok, _ = verify(fixed_code, t["test_imports"], t["test_list"])
            if ok:
                stats["repaired"] += 1
                train_examples.append(
                    {
                        "prompt": make_solve_prompt(t),
                        "completion": f"```python\n{fixed_code}\n```",
                        "weight": 1.5,
                        "source": "repaired_amortized",
                    }
                )
                train_examples.append(
                    {
                        "prompt": rep_prompt,
                        "completion": rep_raw,
                        "weight": 1.0,
                        "source": "repaired_trace",
                    }
                )

    return train_examples, stats, (time.time() - t0) / 60.0
