"""TTAC: Test-Time Abstraction Compilation simulation (Tier 0, CPU only).

Simulates the core TTAC claim: when a small model fails a target task, it can
generate verified stepping-stone subproblems and either
  (a) use them as in-context examples (prompt-only), or
  (b) run ephemeral weight adaptation on them (TTAC),
then solve the target.

This is a *simulation harness* — no neural model or GPU is involved. It models
a solver as a skill-weighted predictor and measures whether ephemeral weight
adaptation on verified stepping stones out-performs pure in-context examples.

Pre-registration for TTAC will live in docs/experiments_ttac.md (drafted after
the VMAC pilot verdict, per docs/research_thesis.md §9).
"""

from .experiment import ExperimentResult, TrialResult, generate_target_suite, run_ttac_comparison, save_result
from .solver import SimulatedSolver
from .stepping_stones import generate_stepping_stones, verify_stones
from .tasks import PRIMITIVES, Task, all_generators, make_task

__all__ = [
    "SimulatedSolver",
    "Task",
    "PRIMITIVES",
    "make_task",
    "all_generators",
    "generate_stepping_stones",
    "verify_stones",
    "run_ttac_comparison",
    "generate_target_suite",
    "save_result",
    "TrialResult",
    "ExperimentResult",
]
