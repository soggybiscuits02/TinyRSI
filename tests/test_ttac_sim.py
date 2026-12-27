"""Tests for the TTAC simulation harness (CPU, no GPU)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from tinyrsi.ttac_sim import (
    SimulatedSolver,
    Task,
    PRIMITIVES,
    make_task,
    all_generators,
    generate_stepping_stones,
    run_ttac_comparison,
    generate_target_suite,
)
from tinyrsi.ttac_sim.tasks import (
    generate_prefix_sum_tasks,
    generate_suffix_sum_tasks,
    generate_running_max_tasks,
    generate_composed_tasks,
)


# ---------------------------------------------------------------------------
# Solver basics
# ---------------------------------------------------------------------------

def test_solver_knows_base_skills():
    s = SimulatedSolver(seed=0, base_confidence=0.5)
    for p in s.skills:
        assert s.skills[p] == 0.5


def test_solve_probability_requires_all_primitives():
    from tinyrsi.ttac_sim.tasks import make_task, PRIMITIVES
    t = make_task("t/0", [1, 2, 3], PRIMITIVES["prefix_sum"][0], ["prefix_sum"], "easy")
    s = SimulatedSolver(seed=0, base_confidence=0.5)
    assert s.solve_probability(t) == 0.5

    t2 = make_task("t/1", [1, 2, 3], lambda a: a, ["prefix_sum", "running_max"], "hard")
    assert s.solve_probability(t2) == 0.25  # 0.5 * 0.5


def test_attempt_is_stochastic_but_bounded():
    s = SimulatedSolver(seed=42, base_confidence=0.0)
    from tinyrsi.ttac_sim.tasks import make_task, PRIMITIVES
    t = make_task("t/0", [1, 2, 3], PRIMITIVES["prefix_sum"][0], ["prefix_sum"], "easy")
    # With 0 confidence, should never solve (probability 0).
    solved = sum(1 for _ in range(100) if s.attempt(t))
    assert solved == 0

    s2 = SimulatedSolver(seed=42, base_confidence=1.0, adaptation_max=1.0)
    solved = sum(1 for _ in range(100) if s2.attempt(t))
    assert solved == 100


# ---------------------------------------------------------------------------
# Stepping stones
# ---------------------------------------------------------------------------

def test_stepping_stones_are_verified_solvable():
    s = SimulatedSolver(seed=0, base_confidence=0.9)
    from tinyrsi.ttac_sim.tasks import make_task, PRIMITIVES
    target = make_task("target/0", [1, 2, 3, 4, 5], PRIMITIVES["prefix_sum"][0], ["prefix_sum"], "medium")
    stones = generate_stepping_stones(s, target, n_stones=4, seed=7)
    assert len(stones) > 0
    for stone in stones:
        # Each stone must be no longer than target (simpler or equal size).
        assert len(stone.input) <= len(target.input)
        # Each stone must be solver-solvable (verified).
        assert s.attempt(stone, use_adaptation=False)


def test_stepping_stones_match_target_primitives():
    s = SimulatedSolver(seed=0, base_confidence=0.99, adaptation_max=1.0)
    from tinyrsi.ttac_sim.tasks import make_task, PRIMITIVES
    target = make_task("target/0", [1, 2, 3], PRIMITIVES["suffix_sum"][0], ["suffix_sum"], "easy")
    stones = generate_stepping_stones(s, target, n_stones=4, seed=7)
    assert len(stones) == 4
    for stone in stones:
        # Stones are either the target primitive (suffix_sum) or a fallback
        # (identity); all must be verified solvable and simpler than target.
        assert stone.required_primitives[0] in ("suffix_sum", "identity")
        assert len(stone.input) <= len(target.input)
        assert s.attempt(stone, use_adaptation=False)


# ---------------------------------------------------------------------------
# Adaptation
# ---------------------------------------------------------------------------

def test_adaptation_increases_skill():
    s = SimulatedSolver(seed=0, base_confidence=0.1)
    from tinyrsi.ttac_sim.tasks import make_task, PRIMITIVES
    ex = make_task("ex/0", [1, 2, 3], PRIMITIVES["prefix_sum"][0], ["prefix_sum"], "easy")
    before = s.effective_skill("prefix_sum")
    s.adapt_on_verified([ex])
    after = s.effective_skill("prefix_sum")
    assert after > before
    assert after <= s.adaptation_max


def test_adaptation_is_ephemeral_reset():
    s = SimulatedSolver(seed=0, base_confidence=0.1)
    from tinyrsi.ttac_sim.tasks import make_task, PRIMITIVES
    ex = make_task("ex/0", [1, 2, 3], PRIMITIVES["prefix_sum"][0], ["prefix_sum"], "easy")
    s.adapt_on_verified([ex])
    assert s.effective_skill("prefix_sum") > s.base_confidence
    s.reset_adaptation()
    assert s.effective_skill("prefix_sum") == s.base_confidence


def test_prompt_only_does_not_change_skills():
    s = SimulatedSolver(seed=0, base_confidence=0.1)
    from tinyrsi.ttac_sim.tasks import make_task, PRIMITIVES
    ex = make_task("ex/0", [1, 2, 3], PRIMITIVES["prefix_sum"][0], ["prefix_sum"], "easy")
    before = dict(s.skills)
    s.attempt_with_context(ex, [ex])
    assert s.skills == before  # skills unchanged
    # But adaptation delta should be reset after the attempt.
    assert all(v == 0.0 for v in s._adaptation_delta.values())


# ---------------------------------------------------------------------------
# Full comparison experiment
# ---------------------------------------------------------------------------

def test_ttac_comparison_runs_and_produces_summary():
    rng = random.Random(123)
    suite = generate_target_suite(rng, n_per_family=8)
    result = run_ttac_comparison(suite, seed=99, n_attempts_per_mode=5, n_stepping_stones=4)
    assert result.n_tasks == len(suite)
    assert 0.0 <= result.baseline_rate <= 1.0
    assert 0.0 <= result.prompt_only_rate <= 1.0
    assert 0.0 <= result.ttac_rate <= 1.0
    summary = result.summary()
    assert "ttac_vs_baseline_gain" in summary
    assert "ttac_vs_prompt_gain" in summary


def test_ttac_beats_baseline_on_composed_tasks():
    """On hard composed tasks requiring two primitives, TTAC (adaptation on
    verified stepping stones for one primitive) should outperform baseline and
    prompt-only when the solver's base confidence is low."""
    rng = random.Random(2024)
    # Only composed (hard) tasks — solver needs two primitives it likely doesn't know.
    gens = all_generators()
    composed = gens["composed"](rng, 30)
    result = run_ttac_comparison(composed, seed=5, n_attempts_per_mode=10, n_stepping_stones=6)

    # With low base confidence, baseline should be near zero.
    assert result.baseline_rate < 0.4, f"baseline too high: {result.baseline_rate}"
    # TTAC should improve over baseline.
    assert result.ttac_rate >= result.baseline_rate, (
        f"TTAC {result.ttac_rate} < baseline {result.baseline_rate}"
    )
    # TTAC should at least match prompt-only (adaptation is stronger than context).
    assert result.ttac_rate >= result.prompt_only_rate, (
        f"TTAC {result.ttac_rate} < prompt-only {result.prompt_only_rate}"
    )


def test_seed_reproducibility():
    rng1 = random.Random(7)
    rng2 = random.Random(7)
    suite1 = generate_target_suite(rng1, n_per_family=5)
    suite2 = generate_target_suite(rng2, n_per_family=5)
    r1 = run_ttac_comparison(suite1, seed=42, n_attempts_per_mode=3, n_stepping_stones=3)
    r2 = run_ttac_comparison(suite2, seed=42, n_attempts_per_mode=3, n_stepping_stones=3)
    assert r1.summary() == r2.summary()
