"""Deterministic ARDIV-Compose task generator.

Generates program-synthesis tasks for six structural families. All generation is
deterministic given a seed; no model is involved. Produces a full task record
(oracle view: family, tags, reference, hidden tests) and a model prompt view
(spec, signature, public tests, entry point only).

Pre-registration locks (docs/experiments_ardiv_compose.md §2):
- Dev/train/audit: F1_SEQ_SCAN, F2_INTERVAL_SWEEP, F3_WINDOW_AGG only.
- Sealed transfer: F4_TREE_FOLD, F5_SEQ_DP, F6_CROSS_FAMILY only.
- Surface identifiers alpha-renamed per task from a pinned seed.
- Dedup by canonical semantic/AST hash.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .dsl import ALL_TEMPLATES, DEV_FAMILIES, FAMILY_OF_TEMPLATE, SEALED_FAMILIES, ReferenceImpl
from .rename import _strip_annotations, alpha_rename_source

ENTRY_POINT = "solve"
SIGNATURE = "def solve(data):"


# ---------------------------------------------------------------------------
# Natural-language spec templates (model-visible; no family/generator names).
# ---------------------------------------------------------------------------

SPEC_TEMPLATES: Dict[str, str] = {
    "F1_prefix_sum": (
        "Given a list of integers `data`, return a list of the same length where "
        "element i is the sum of data[0] through data[i] (the prefix sums). "
        "Input: a list of integers. Output: a list of integers."
    ),
    "F1_suffix_sum": (
        "Given a list of integers `data`, return a list of the same length where "
        "element i is the sum of data[i] through the last element (the suffix sums). "
        "Input: a list of integers. Output: a list of integers."
    ),
    "F1_running_max": (
        "Given a list of integers `data`, return a list of the same length where "
        "element i is the maximum value seen from data[0] through data[i]. "
        "Input: a list of integers. Output: a list of integers."
    ),
    "F1_running_min": (
        "Given a list of integers `data`, return a list of the same length where "
        "element i is the minimum value seen from data[0] through data[i]. "
        "Input: a list of integers. Output: a list of integers."
    ),
    "F1_running_count_gt": (
        "Given a list whose first element is a threshold T and whose remaining "
        "elements are values, return a list of the same length as the values where "
        "element i is the count of values seen so far (among the values) that are "
        "strictly greater than T. Input: a list of integers [T, v1, v2, ...]. "
        "Output: a list of integers."
    ),
    "F1_difference_array": (
        "Given a list of integers `data`, return its forward difference array: "
        "element 0 is data[0], and element i (i>0) is data[i] - data[i-1]. "
        "Input: a list of integers. Output: a list of integers."
    ),
    "F2_merge_intervals": (
        "Given a list of integer intervals [start, end], merge all overlapping or "
        "touching intervals and return the merged list sorted by start. Input: a "
        "list of [start, end] pairs. Output: a list of merged [start, end] pairs."
    ),
    "F2_total_coverage": (
        "Given a list of integer intervals [start, end], return the total length "
        "covered by their union. Input: a list of [start, end] pairs. "
        "Output: a single integer."
    ),
    "F2_interval_stabbing": (
        "Given a set of intervals and a list of query points, return for each query "
        "point the number of intervals that contain it (inclusive of endpoints). "
        "Input: a dict with keys \"intervals\" (list of [start, end]) and "
        "\"queries\" (list of integers). Output: a list of integers."
    ),
    "F2_insert_interval": (
        "Given a sorted list of non-overlapping intervals and one new interval, "
        "insert the new interval and merge as needed, returning the resulting "
        "sorted non-overlapping list. Input: a dict with keys \"intervals\" "
        "(sorted non-overlapping [start, end] pairs) and \"new\" (a [start, end] "
        "pair). Output: a list of [start, end] pairs."
    ),
    "F2_gaps": (
        "Given a list of integer intervals, return the gaps between their merged "
        "union as [end_of_one, start_of_next] pairs. Input: a list of [start, end] "
        "pairs. Output: a list of [start, end] gap pairs."
    ),
    "F3_sliding_max": (
        "Given a list of integers and a window size k, return the maximum value in "
        "each contiguous window of length k, sliding from left to right. Input: a "
        "dict with keys \"arr\" (list of integers) and \"k\" (integer). "
        "Output: a list of integers."
    ),
    "F3_sliding_sum": (
        "Given a list of integers and a window size k, return the sum of each "
        "contiguous window of length k. Input: a dict with keys \"arr\" (list of "
        "integers) and \"k\" (integer). Output: a list of integers."
    ),
    "F3_longest_subarray_bounded": (
        "Given a list of integers and a limit, return the length of the longest "
        "contiguous subarray where the difference between its maximum and minimum "
        "is at most the limit. Input: a dict with keys \"arr\" (list of integers) "
        "and \"limit\" (integer). Output: a single integer."
    ),
    "F4_tree_sum": (
        "Given a binary tree encoded as [value, left, right] (left/right are null "
        "or another tree), return the sum of all node values. Input: a nested tree "
        "list. Output: a single integer."
    ),
    "F4_tree_depth": (
        "Given a binary tree encoded as [value, left, right], return its maximum "
        "depth (number of nodes on the longest root-to-leaf path). Input: a nested "
        "tree list. Output: a single integer."
    ),
    "F4_tree_leaf_count": (
        "Given a binary tree encoded as [value, left, right], return the number of "
        "leaf nodes (nodes with no children). Input: a nested tree list. "
        "Output: a single integer."
    ),
    "F4_tree_path_sums": (
        "Given a binary tree encoded as [value, left, right], return the list of "
        "root-to-leaf path sums in left-to-right order. Input: a nested tree list. "
        "Output: a list of integers."
    ),
    "F5_max_subarray_sum": (
        "Given a list of integers, return the maximum sum of any contiguous "
        "subarray. Input: a list of integers. Output: a single integer."
    ),
    "F5_lis": (
        "Given a list of integers, return the length of the longest strictly "
        "increasing subsequence. Input: a list of integers. Output: a single integer."
    ),
    "F5_min_cost_climb": (
        "Given a list of stair costs, you may start at stair 0 or 1 and may climb "
        "one or two stairs at a time, paying the cost of each stair you land on. "
        "Return the minimum cost to reach the top. Input: a list of integers. "
        "Output: a single integer."
    ),
    "F5_coin_change": (
        "Given a list of coin denominations and a target amount, return the minimum "
        "number of coins needed to make the amount, or -1 if impossible. Input: a "
        "dict with keys \"coins\" (list of integers) and \"amount\" (integer). "
        "Output: a single integer."
    ),
    "F6_scan_then_coverage": (
        "Given a list of integers, compute its prefix sums, then form intervals "
        "between consecutive prefix sums [p[i], p[i+1]] (ordered low-to-high), and "
        "return the total length covered by the union of those intervals. Input: a "
        "dict with key \"arr\" (list of integers). Output: a single integer."
    ),
    "F6_dp_on_tree_leaf_sequence": (
        "Given a binary tree encoded as [value, left, right], collect its leaf "
        "values in left-to-right order, then return the maximum sum of any "
        "contiguous subsequence of those leaf values. Input: a nested tree list. "
        "Output: a single integer."
    ),
    "F6_window_over_tree_depths": (
        "Given a binary tree encoded as [value, left, right] and a window size k, "
        "compute the number of nodes at each depth (BFS levels), then return the "
        "maximum within each contiguous window of k depths. Input: a dict with "
        "keys \"tree\" (nested tree list) and \"k\" (integer). Output: a list of "
        "integers."
    ),
}


@dataclass
class TaskRecord:
    task_id: str
    family: str
    split: str
    template_id: str
    seed: int
    size: int
    difficulty: str
    prompt_spec: str
    signature: str
    entry_point: str
    public_tests: List[Dict[str, Any]]
    hidden_tests: List[Dict[str, Any]]
    reference_code: str
    metadata: Dict[str, Any]
    canonical_hash: str

    def prompt_view(self) -> Dict[str, Any]:
        """What is shown to the model: no family, tags, reference, or hidden tests."""
        return {
            "task_id": self.task_id,
            "spec": self.prompt_spec,
            "signature": self.signature,
            "entry_point": self.entry_point,
            "public_tests": self.public_tests,
        }


def _canonical_hash(template_id: str, seed: int, data: Any) -> str:
    h = hashlib.sha256()
    h.update(template_id.encode())
    h.update(b"|")
    h.update(str(seed).encode())
    h.update(b"|")
    h.update(json.dumps(data, sort_keys=True).encode())
    return h.hexdigest()


def _make_tests(
    template_id: str,
    rng: random.Random,
    size: int,
    gen: Callable,
    n_public: int = 4,
    n_hidden: int = 12,
    max_size_cap: int = 40,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Any]:
    """Generate public and hidden tests by running the reference on generated inputs."""
    _, input_gen, _, _ = ALL_TEMPLATES[template_id]
    public_tests: List[Dict[str, Any]] = []
    hidden_tests: List[Dict[str, Any]] = []
    seen_inputs = set()

    def make_one() -> Dict[str, Any]:
        while True:
            data = input_gen(rng, size)
            key = json.dumps(data, sort_keys=True)
            if key in seen_inputs:
                continue
            seen_inputs.add(key)
            expected = solve_with_ref(template_id, data)
            return {"input": data, "expected": expected}

    for _ in range(n_public):
        public_tests.append(make_one())
    for _ in range(n_hidden):
        hidden_tests.append(make_one())

    # One representative input for the signature/example in the spec.
    sample_input = input_gen(rng, min(size, max_size_cap))
    return public_tests, hidden_tests, sample_input


_ref_cache: Dict[str, Any] = {}


def solve_with_ref(template_id: str, data: Any) -> Any:
    fn, _, _, _ = ALL_TEMPLATES[template_id]
    return fn(data)


def _render_code(template_id: str, rng: random.Random) -> str:
    """Render the alpha-renamed reference implementation as a full module with
    a top-level ``def solve(data):`` entry point."""
    import inspect

    func = _TEMPLATE_FUNCTIONS[template_id]
    original_name = func.__name__
    source = inspect.getsource(func)
    # Strip type annotations (they reference typing imports not present in the
    # extracted snippet), then map the original def name to the fixed entry
    # point so the def and every recursive call use `solve` consistently.
    source = _strip_annotations(source)
    renamed = alpha_rename_source(
        source, rng, keep=set(), force_map={original_name: ENTRY_POINT}
    )
    return renamed


# Map template_id -> reference function object, populated below.
_TEMPLATE_FUNCTIONS: Dict[str, Callable] = {}


def _populate_template_functions() -> None:
    import tinyrsi.ardiv_compose.dsl as dsl_mod

    for template_id, impl in ALL_TEMPLATES.items():
        fn = impl[0]
        _TEMPLATE_FUNCTIONS[template_id] = fn


_populate_template_functions()


def generate_tasks(
    family_filter: set[str],
    template_ids: List[str],
    count: int,
    start_seed: int,
    split: str,
    size_min: int = 4,
    size_max: int = 24,
    n_public: int = 4,
    n_hidden: int = 12,
) -> List[TaskRecord]:
    """Generate `count` deterministic tasks across the given templates."""
    rng = random.Random(start_seed)
    tasks: List[TaskRecord] = []
    seen_hashes: set[str] = set()
    task_counter = 0

    # Round-robin templates to ensure coverage.
    idx = 0
    attempts = 0
    max_attempts = count * 50
    while len(tasks) < count and attempts < max_attempts:
        attempts += 1
        template_id = template_ids[idx % len(template_ids)]
        idx += 1
        seed = start_seed + len(tasks) + attempts * 1000
        task_rng = random.Random(seed)
        size = task_rng.randint(size_min, size_max)
        family = FAMILY_OF_TEMPLATE[template_id]
        if family not in family_filter:
            continue

        impl: ReferenceImpl = ALL_TEMPLATES[template_id]
        _, input_gen, tags, difficulty = impl

        public_tests, hidden_tests, sample_input = _make_tests(
            template_id, task_rng, size, input_gen, n_public=n_public, n_hidden=n_hidden
        )

        task_id = f"ardiv/{family}/{task_counter:05d}"
        canon = _canonical_hash(template_id, seed, sample_input)
        if canon in seen_hashes:
            continue
        seen_hashes.add(canon)

        reference_code = _render_code(template_id, task_rng)
        spec = SPEC_TEMPLATES[template_id]

        record = TaskRecord(
            task_id=task_id,
            family=family,
            split=split,
            template_id=template_id,
            seed=seed,
            size=size,
            difficulty=difficulty,
            prompt_spec=spec,
            signature=SIGNATURE,
            entry_point=ENTRY_POINT,
            public_tests=public_tests,
            hidden_tests=hidden_tests,
            reference_code=reference_code,
            metadata={
                "template_id": template_id,
                "family": family,
                "structural_tags": tags,
                "difficulty": difficulty,
                "size": size,
                "canonical_hash": canon,
                "input_structure_sample": sample_input,
            },
            canonical_hash=canon,
        )
        tasks.append(record)
        task_counter += 1

    if len(tasks) < count:
        raise RuntimeError(
            f"Could only generate {len(tasks)}/{count} tasks (dedup/attempts exhausted)"
        )
    return tasks


def generate_train_dev_audit(
    train_count: int = 1200,
    dev_count: int = 300,
    audit_count: int = 300,
    base_seed: int = 20261227,
) -> Dict[str, List[TaskRecord]]:
    """Generate compose_train, compose_dev, compose_audit (dev families only)."""
    dev_templates = [t for t in ALL_TEMPLATES if FAMILY_OF_TEMPLATE[t] in DEV_FAMILIES]
    return {
        "compose_train": generate_tasks(
            DEV_FAMILIES, dev_templates, train_count, base_seed, "compose_train"
        ),
        "compose_dev": generate_tasks(
            DEV_FAMILIES, dev_templates, dev_count, base_seed + 100000, "compose_dev"
        ),
        "compose_audit": generate_tasks(
            DEV_FAMILIES, dev_templates, audit_count, base_seed + 200000, "compose_audit"
        ),
    }


def generate_sealed_transfer(
    count_per_family: int = 150,
    base_seed: int = 20261227,
    scale_tag: str = "v1",
) -> List[TaskRecord]:
    """Generate sealed_transfer tasks (sealed families only), one manifest per scale."""
    sealed_templates = [t for t in ALL_TEMPLATES if FAMILY_OF_TEMPLATE[t] in SEALED_FAMILIES]
    # Stagger seeds per family so scales are disjoint.
    tasks: List[TaskRecord] = []
    for family in sorted(SEALED_FAMILIES):
        fam_templates = [t for t in sealed_templates if FAMILY_OF_TEMPLATE[t] == family]
        fam_tasks = generate_tasks(
            {family},
            fam_templates,
            count_per_family,
            base_seed + hash(scale_tag) % 100000 + 300000,
            "sealed_transfer",
        )
        tasks.extend(fam_tasks)
    # Re-number task_ids to be family-prefixed and unique across the sealed set.
    for i, t in enumerate(tasks):
        t.task_id = f"ardiv/sealed/{scale_tag}/{t.family}/{i:05d}"
    return tasks


# Expose template->generator map for verify.py differential fuzzing.
TEMPLATE_GENERATORS: Dict[str, Callable] = {}
for template_id, impl in ALL_TEMPLATES.items():
    _, gen, _, _ = impl
    TEMPLATE_GENERATORS[template_id] = gen


def all_template_ids() -> List[str]:
    return sorted(ALL_TEMPLATES.keys())
