"""Task definitions for TTAC simulation.

Tasks are algorithmic sequence transformations built from primitive operations.
Each task declares which primitives it requires; the simulated solver must know
those primitives to solve it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Sequence


# Primitive operations available in the small DSL.
# Each primitive: (name, fn, description)
PRIMITIVES: dict[str, tuple[Callable[[List[int]], List[int]], str]] = {
    "identity": (lambda arr: list(arr), "return the input unchanged"),
    "increment": (lambda arr: [x + 1 for x in arr], "add 1 to each element"),
    "negate": (lambda arr: [-x for x in arr], "negate each element"),
    "prefix_sum": (
        lambda arr: _scan(arr, lambda a, b: a + b, 0),
        "running sum of elements",
    ),
    "suffix_sum": (
        lambda arr: list(reversed(_scan(list(reversed(arr)), lambda a, b: a + b, 0))),
        "running sum from the right",
    ),
    "running_max": (
        lambda arr: _scan(arr, lambda a, b: max(a, b), float("-inf")),
        "running maximum",
    ),
    "running_min": (
        lambda arr: _scan(arr, lambda a, b: min(a, b), float("inf")),
        "running minimum",
    ),
    "difference": (
        lambda arr: [arr[0]] + [arr[i] - arr[i - 1] for i in range(1, len(arr))] if arr else [],
        "forward difference array",
    ),
    "filter_positive": (lambda arr: [x for x in arr if x > 0], "keep only positive values"),
    "map_abs": (lambda arr: [abs(x) for x in arr], "absolute value of each element"),
}


def _scan(arr: List[int], op: Callable[[int, int], int], init: int) -> List[int]:
    out: List[int] = []
    acc = init
    for v in arr:
        acc = op(acc, v)
        out.append(acc)
    return out


@dataclass
class Task:
    """An algorithmic task: input -> expected output, with required primitives."""

    task_id: str
    input: List[int]
    expected: List[int]
    required_primitives: List[str]
    difficulty: str  # "easy" | "medium" | "hard"
    primitive_chain: List[str] = field(default_factory=list)

    def solve_probability(self, skill_confidence: dict[str, float]) -> float:
        """Probability the solver solves this task given its skill confidences."""
        if not self.required_primitives:
            return 1.0
        prob = 1.0
        for p in self.required_primitives:
            prob *= skill_confidence.get(p, 0.0)
        return prob

    def is_solved_by(self, output: List[int]) -> bool:
        return output == self.expected


@dataclass
class TaskFamily:
    """A family of related tasks sharing a primitive structure."""

    name: str
    primitive: str  # the core primitive this family teaches
    generator: Callable[[random.Random, int], List[int]]
    n_variants: int = 50


def make_task(
    task_id: str,
    input_arr: List[int],
    fn: Callable[[List[int]], List[int]],
    required: List[str],
    difficulty: str,
    chain: List[str] | None = None,
) -> Task:
    expected = fn(input_arr)
    return Task(
        task_id=task_id,
        input=input_arr,
        expected=expected,
        required_primitives=required,
        difficulty=difficulty,
        primitive_chain=chain or list(required),
    )


# ---------------------------------------------------------------------------
# Task generators: families of related tasks
# ---------------------------------------------------------------------------

def _gen_seq(rng: random.Random, length: int) -> List[int]:
    return [rng.randint(-20, 20) for _ in range(length)]


def generate_prefix_sum_tasks(rng: random.Random, count: int) -> List[Task]:
    """Tasks requiring the prefix_sum primitive (easy -> hard by length)."""
    tasks: List[Task] = []
    for i in range(count):
        length = rng.randint(3, 12)
        arr = _gen_seq(rng, length)
        difficulty = "easy" if length <= 5 else ("medium" if length <= 8 else "hard")
        tasks.append(
            make_task(
                f"ps/{i:04d}",
                arr,
                PRIMITIVES["prefix_sum"][0],
                ["prefix_sum"],
                difficulty,
                chain=["prefix_sum"],
            )
        )
    return tasks


def generate_suffix_sum_tasks(rng: random.Random, count: int) -> List[Task]:
    """Tasks requiring suffix_sum (shares prefix_sum accumulation skill)."""
    tasks: List[Task] = []
    for i in range(count):
        length = rng.randint(3, 12)
        arr = _gen_seq(rng, length)
        difficulty = "easy" if length <= 5 else ("medium" if length <= 8 else "hard")
        tasks.append(
            make_task(
                f"ss/{i:04d}",
                arr,
                PRIMITIVES["suffix_sum"][0],
                ["suffix_sum"],
                difficulty,
                chain=["suffix_sum"],
            )
        )
    return tasks


def generate_running_max_tasks(rng: random.Random, count: int) -> List[Task]:
    """Tasks requiring running_max."""
    tasks: List[Task] = []
    for i in range(count):
        length = rng.randint(3, 12)
        arr = _gen_seq(rng, length)
        difficulty = "easy" if length <= 5 else ("medium" if length <= 8 else "hard")
        tasks.append(
            make_task(
                f"rm/{i:04d}",
                arr,
                PRIMITIVES["running_max"][0],
                ["running_max"],
                difficulty,
                chain=["running_max"],
            )
        )
    return tasks


def generate_composed_tasks(rng: random.Random, count: int) -> List[Task]:
    """Hard tasks requiring TWO primitives (e.g., negate then prefix_sum).

    These test whether stepping-stone adaptation on one primitive helps compose.
    """
    tasks: List[Task] = []
    compositions = [
        ("negate", "prefix_sum"),
        ("increment", "running_max"),
        ("map_abs", "prefix_sum"),
        ("difference", "prefix_sum"),
    ]
    for i in range(count):
        p1, p2 = compositions[i % len(compositions)]
        length = rng.randint(4, 10)
        arr = _gen_seq(rng, length)
        fn1 = PRIMITIVES[p1][0]
        fn2 = PRIMITIVES[p2][0]
        composed = lambda a, f1=fn1, f2=fn2: f2(f1(a))
        tasks.append(
            make_task(
                f"comp/{i:04d}",
                arr,
                composed,
                [p1, p2],
                "hard",
                chain=[p1, p2],
            )
        )
    return tasks


def all_generators() -> dict[str, Callable[[random.Random, int], List[Task]]]:
    return {
        "prefix_sum": generate_prefix_sum_tasks,
        "suffix_sum": generate_suffix_sum_tasks,
        "running_max": generate_running_max_tasks,
        "composed": generate_composed_tasks,
    }
