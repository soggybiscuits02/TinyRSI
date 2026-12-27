"""Verified stepping-stone generator for TTAC.

When the solver fails a target task, this generates simpler related subproblems
that are *verified solvable* by the base solver. These serve as the support set
for either in-context prompting (prompt-only) or ephemeral weight adaptation
(TTAC).
"""

from __future__ import annotations

import random
from typing import Callable, Sequence

from .solver import SimulatedSolver
from .tasks import PRIMITIVES, Task, generate_prefix_sum_tasks, generate_suffix_sum_tasks, generate_running_max_tasks


def generate_stepping_stones(
    solver: SimulatedSolver,
    target: Task,
    n_stones: int = 6,
    seed: int = 0,
) -> list[Task]:
    """Generate `n_stones` verified stepping-stone tasks for `target`.

    Stepping stones are simpler instances of the same primitive(s) required by
    the target. Each stone is verified solvable by `solver` (base solver must
    solve it). Returns only stones the solver can already solve — these are the
    "verified support" for adaptation.
    """
    rng = random.Random(seed)
    stones: list[Task] = []

    # Map primitive -> generator function for stone tasks.
    gen_map: dict[str, Callable[[random.Random, int], list[Task]]] = {
        "prefix_sum": generate_prefix_sum_tasks,
        "suffix_sum": generate_suffix_sum_tasks,
        "running_max": generate_running_max_tasks,
    }

    # For each required primitive, generate short (easy) instances.
    per_primitive = max(1, n_stones // max(len(target.required_primitives), 1))
    for prim in target.required_primitives:
        if prim not in gen_map:
            continue
        gen = gen_map[prim]
        candidates = gen(rng, per_primitive * 3)
        # Filter: stones must be shorter/easier than target and solver-solvable.
        for cand in candidates:
            if len(stones) >= n_stones:
                break
            if len(cand.input) > len(target.input):
                continue  # stone must be no longer than target
            if solver.attempt(cand, use_adaptation=False):
                stones.append(cand)

    # Fallback: if not enough stones, add easy identity/increment tasks.
    if len(stones) < n_stones:
        from .tasks import make_task

        for i in range(n_stones - len(stones)):
            arr = [rng.randint(-5, 5) for _ in range(3)]
            fb = make_task(
                f"fb/{seed}/{i}",
                arr,
                PRIMITIVES["identity"][0],
                ["identity"],
                "easy",
                chain=["identity"],
            )
            if solver.attempt(fb, use_adaptation=False):
                stones.append(fb)

    return stones


def verify_stones(solver: SimulatedSolver, stones: Sequence[Task]) -> list[Task]:
    """Return stones that the base solver can solve (verified support)."""
    return [s for s in stones if solver.attempt(s, use_adaptation=False)]
