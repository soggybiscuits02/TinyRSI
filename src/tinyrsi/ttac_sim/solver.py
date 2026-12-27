"""Simulated solver for TTAC comparison.

The solver maintains per-primitive skill confidences. Solving a task requires
knowing all its required primitives. Two adaptation modes are compared:

  * prompt-only: stepping stones give a temporary in-context boost (no weight
    change). The boost decays after the target attempt.
  * TTAC: verified stepping stones cause an ephemeral weight update — skill
    confidences increase. After the target attempt, weights are reset (the
    adapter is discarded).
"""

from __future__ import annotations

import random
from typing import Callable, Sequence

from .tasks import PRIMITIVES, Task


class SimulatedSolver:
    def __init__(
        self,
        base_confidence: float = 0.3,
        seed: int = 0,
        in_context_boost: float = 1.8,
        adaptation_lr: float = 0.25,
        adaptation_max: float = 0.95,
    ):
        self.rng = random.Random(seed)
        self.base_confidence = base_confidence
        self.in_context_boost = in_context_boost
        self.adaptation_lr = adaptation_lr
        self.adaptation_max = adaptation_max
        # Persistent skill confidences (the "weights").
        self.skills: dict[str, float] = {name: base_confidence for name in PRIMITIVES}
        # Ephemeral adaptation delta (TTAC scratchpad). Reset after each target.
        self._adaptation_delta: dict[str, float] = {name: 0.0 for name in PRIMITIVES}

    # ------------------------------------------------------------------
    # Core solve
    # ------------------------------------------------------------------

    def effective_skill(self, primitive: str) -> float:
        """Current effective confidence for a primitive (skills + adaptation)."""
        base = self.skills.get(primitive, self.base_confidence)
        delta = self._adaptation_delta.get(primitive, 0.0)
        return min(self.adaptation_max, base + delta)

    def solve_probability(self, task: Task, include_adaptation: bool = True) -> float:
        if not task.required_primitives:
            return 1.0
        prob = 1.0
        for p in task.required_primitives:
            conf = self.effective_skill(p) if include_adaptation else self.skills.get(
                p, self.base_confidence
            )
            prob *= conf
        return prob

    def attempt(self, task: Task, use_adaptation: bool = True) -> bool:
        """Single stochastic solve attempt. Returns True if solved."""
        p = self.solve_probability(task, include_adaptation=use_adaptation)
        return self.rng.random() < p

    # ------------------------------------------------------------------
    # Prompt-only (in-context) boost
    # ------------------------------------------------------------------

    def in_context_boost_for(self, examples: Sequence[Task]) -> dict[str, float]:
        """Compute a temporary per-primitive boost from seeing verified examples.

        Does NOT modify self.skills. Caller applies the boost temporarily.
        """
        boost: dict[str, float] = {}
        for ex in examples:
            for p in ex.required_primitives:
                # Each verified example of a primitive adds evidence.
                boost[p] = boost.get(p, 0.0) + 0.15
        # Cap the boost.
        return {p: min(v, 0.6) for p, v in boost.items()}

    def attempt_with_context(
        self, task: Task, context_examples: Sequence[Task]
    ) -> bool:
        """Attempt with a temporary in-context boost from context_examples.

        Skills are NOT modified. The boost is applied only for this attempt.
        """
        boost = self.in_context_boost_for(context_examples)
        old_delta = dict(self._adaptation_delta)
        try:
            for p, b in boost.items():
                self._adaptation_delta[p] = old_delta.get(p, 0.0) + b
            return self.attempt(task, use_adaptation=True)
        finally:
            self._adaptation_delta = old_delta

    # ------------------------------------------------------------------
    # TTAC ephemeral adaptation
    # ------------------------------------------------------------------

    def adapt_on_verified(self, examples: Sequence[Task]) -> None:
        """Ephemeral weight update on verified stepping-stone examples.

        Increases skill confidences for primitives demonstrated by the examples.
        This simulates running gradient steps on verified support data.
        """
        for ex in examples:
            for p in ex.required_primitives:
                cur = self._adaptation_delta.get(p, 0.0)
                # Learning-rate style update toward 1.0.
                self._adaptation_delta[p] = min(
                    self.adaptation_max - self.skills.get(p, self.base_confidence),
                    cur + self.adaptation_lr * (1.0 - self.skills.get(p, self.base_confidence)),
                )

    def reset_adaptation(self) -> None:
        """Discard ephemeral adaptation (the scratchpad LoRA is thrown away)."""
        self._adaptation_delta = {name: 0.0 for name in PRIMITIVES}

    # ------------------------------------------------------------------
    # Persistent learning (not used in TTAC proper; for baselines)
    # ------------------------------------------------------------------

    def consolidate(self, examples: Sequence[Task]) -> None:
        """Permanently increase skills from verified examples (not ephemeral)."""
        for ex in examples:
            for p in ex.required_primitives:
                cur = self.skills.get(p, self.base_confidence)
                self.skills[p] = min(self.adaptation_max, cur + self.adaptation_lr * 0.5)
