"""TTAC comparison experiment.

Compares three modes on a held-out set of target tasks:
  * baseline: solver attempts target directly
  * prompt-only: solver sees verified stepping stones as in-context examples
  * TTAC: solver adapts ephemeral weights on verified stepping stones, then
    attempts target and discards the adaptation

Uses paired evaluation: the same target tasks and same solver seed are used
across all modes, so differences are attributable to the adaptation mode.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

from .solver import SimulatedSolver
from .stepping_stones import generate_stepping_stones
from .tasks import Task, all_generators


@dataclass
class TrialResult:
    task_id: str
    family: str
    difficulty: str
    baseline_solved: bool
    prompt_only_solved: bool
    ttac_solved: bool
    n_stepping_stones: int
    baseline_prob: float
    prompt_only_prob: float
    ttac_prob: float


@dataclass
class ExperimentResult:
    n_tasks: int
    baseline_rate: float
    prompt_only_rate: float
    ttac_rate: float
    ttac_vs_baseline_gain: float
    ttac_vs_prompt_gain: float
    prompt_vs_baseline_gain: float
    trials: list[TrialResult]
    seed: int

    def summary(self) -> dict:
        return {
            "n_tasks": self.n_tasks,
            "baseline_rate": round(self.baseline_rate, 4),
            "prompt_only_rate": round(self.prompt_only_rate, 4),
            "ttac_rate": round(self.ttac_rate, 4),
            "ttac_vs_baseline_gain": round(self.ttac_vs_baseline_gain, 4),
            "ttac_vs_prompt_gain": round(self.ttac_vs_prompt_gain, 4),
            "prompt_vs_baseline_gain": round(self.prompt_vs_baseline_gain, 4),
            "seed": self.seed,
        }


def run_ttac_comparison(
    target_tasks: Sequence[Task],
    seed: int = 0,
    n_attempts_per_mode: int = 20,
    n_stepping_stones: int = 6,
) -> ExperimentResult:
    """Run paired TTAC comparison on `target_tasks`.

    For each task, a fresh solver is created per mode with the same seed so
    skill confidences are identical at the start. Stepping stones are generated
    once per task (from the baseline solver's perspective) and reused across
    modes.
    """
    trials: list[TrialResult] = []

    for target in target_tasks:
        # Generate stepping stones from a baseline solver's perspective.
        base_solver = SimulatedSolver(seed=seed)
        stones = generate_stepping_stones(base_solver, target, n_stones=n_stepping_stones, seed=seed + 1)
        verified_stones = [s for s in stones if base_solver.attempt(s, use_adaptation=False)]

        # --- Baseline: direct attempt ---
        s_base = SimulatedSolver(seed=seed)
        base_prob = s_base.solve_probability(target, include_adaptation=False)
        base_solved = s_base.attempt(target, use_adaptation=False)

        # --- Prompt-only: context boost from verified stones ---
        s_prompt = SimulatedSolver(seed=seed)
        prompt_prob = s_prompt.solve_probability(target, include_adaptation=False)
        prompt_solved = s_prompt.attempt_with_context(target, verified_stones)

        # --- TTAC: ephemeral adaptation on verified stones ---
        s_ttac = SimulatedSolver(seed=seed)
        ttac_prob_before = s_ttac.solve_probability(target, include_adaptation=False)
        s_ttac.adapt_on_verified(verified_stones)
        ttac_prob_after = s_ttac.solve_probability(target, include_adaptation=True)
        ttac_solved = s_ttac.attempt(target, use_adaptation=True)
        s_ttac.reset_adaptation()  # discard scratchpad LoRA

        trials.append(
            TrialResult(
                task_id=target.task_id,
                family=target.task_id.split("/")[0],
                difficulty=target.difficulty,
                baseline_solved=base_solved,
                prompt_only_solved=prompt_solved,
                ttac_solved=ttac_solved,
                n_stepping_stones=len(verified_stones),
                baseline_prob=base_prob,
                prompt_only_prob=prompt_prob,
                ttac_prob=ttac_prob_after,
            )
        )

    n = len(trials)
    baseline_rate = sum(t.baseline_solved for t in trials) / n if n else 0.0
    prompt_rate = sum(t.prompt_only_solved for t in trials) / n if n else 0.0
    ttac_rate = sum(t.ttac_solved for t in trials) / n if n else 0.0

    return ExperimentResult(
        n_tasks=n,
        baseline_rate=baseline_rate,
        prompt_only_rate=prompt_rate,
        ttac_rate=ttac_rate,
        ttac_vs_baseline_gain=ttac_rate - baseline_rate,
        ttac_vs_prompt_gain=ttac_rate - prompt_rate,
        prompt_vs_baseline_gain=prompt_rate - baseline_rate,
        trials=trials,
        seed=seed,
    )


def generate_target_suite(
    rng: random.Random,
    n_per_family: int = 40,
) -> list[Task]:
    """Generate a held-out target suite across families, including hard composed tasks."""
    gens = all_generators()
    tasks: list[Task] = []
    tasks.extend(gens["prefix_sum"](rng, n_per_family))
    tasks.extend(gens["suffix_sum"](rng, n_per_family))
    tasks.extend(gens["running_max"](rng, n_per_family))
    tasks.extend(gens["composed"](rng, n_per_family))
    rng.shuffle(tasks)
    return tasks


def save_result(result: ExperimentResult, path: str) -> None:
    data = {
        "summary": result.summary(),
        "trials": [asdict(t) for t in result.trials],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
