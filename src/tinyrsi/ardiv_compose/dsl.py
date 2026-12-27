"""Hard reference implementations for ARDIV-Compose primitives.

These are hand-written, independent reference solutions — NOT produced by any
candidate model. Each template is identified by a stable id, implements a pure
function ``solve(data) -> result`` over JSON-serializable inputs, and declares
the structural motif tags used for knockout/probe analysis.

All functions are deterministic and side-effect-free.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

# A reference implementation: (fn, input_generator, tags, difficulty)
#   fn(data) -> result
#   input_generator(rng, size) -> data
ReferenceImpl = Tuple[
    Callable[[object], object],
    Callable[[object, int], object],
    List[str],
    str,
]


# ---------------------------------------------------------------------------
# F1_SEQ_SCAN — flat sequence scans (dev/train/audit only)
# ---------------------------------------------------------------------------

def _ref_prefix_sum(data: List[int]) -> List[int]:
    out: List[int] = []
    acc = 0
    for v in data:
        acc += v
        out.append(acc)
    return out


def _gen_prefix_sum(rng, size: int) -> List[int]:
    return [rng.randint(-50, 50) for _ in range(size)]


def _ref_suffix_sum(data: List[int]) -> List[int]:
    out: List[int] = [0] * len(data)
    acc = 0
    for i in range(len(data) - 1, -1, -1):
        acc += data[i]
        out[i] = acc
    return out


def _gen_suffix_sum(rng, size: int) -> List[int]:
    return [rng.randint(-50, 50) for _ in range(size)]


def _ref_running_max(data: List[int]) -> List[int]:
    out: List[int] = []
    cur = None
    for v in data:
        cur = v if cur is None else max(cur, v)
        out.append(cur)
    return out


def _gen_running_max(rng, size: int) -> List[int]:
    return [rng.randint(-100, 100) for _ in range(size)]


def _ref_running_min(data: List[int]) -> List[int]:
    out: List[int] = []
    cur = None
    for v in data:
        cur = v if cur is None else min(cur, v)
        out.append(cur)
    return out


def _gen_running_min(rng, size: int) -> List[int]:
    return [rng.randint(-100, 100) for _ in range(size)]


def _ref_running_count_gt(data: List[int]) -> List[int]:
    # data = [threshold, *values]; running count of values > threshold
    threshold = data[0]
    values = data[1:]
    out: List[int] = []
    cnt = 0
    for v in values:
        if v > threshold:
            cnt += 1
        out.append(cnt)
    return out


def _gen_running_count_gt(rng, size: int) -> List[int]:
    threshold = rng.randint(-50, 50)
    values = [rng.randint(-100, 100) for _ in range(size)]
    return [threshold] + values


def _ref_difference_array(data: List[int]) -> List[int]:
    # forward difference: d[0] = a[0], d[i] = a[i] - a[i-1]
    if not data:
        return []
    out = [data[0]]
    for i in range(1, len(data)):
        out.append(data[i] - data[i - 1])
    return out


def _gen_difference_array(rng, size: int) -> List[int]:
    return [rng.randint(-50, 50) for _ in range(size)]


F1_TEMPLATES: Dict[str, ReferenceImpl] = {
    "F1_prefix_sum": (_ref_prefix_sum, _gen_prefix_sum, ["seq_scan", "prefix"], "easy"),
    "F1_suffix_sum": (_ref_suffix_sum, _gen_suffix_sum, ["seq_scan", "suffix"], "easy"),
    "F1_running_max": (_ref_running_max, _gen_running_max, ["seq_scan", "running_extrema"], "easy"),
    "F1_running_min": (_ref_running_min, _gen_running_min, ["seq_scan", "running_extrema"], "easy"),
    "F1_running_count_gt": (
        _ref_running_count_gt,
        _gen_running_count_gt,
        ["seq_scan", "running_count"],
        "medium",
    ),
    "F1_difference_array": (
        _ref_difference_array,
        _gen_difference_array,
        ["seq_scan", "difference"],
        "easy",
    ),
}


# ---------------------------------------------------------------------------
# F2_INTERVAL_SWEEP — sorted endpoint sweeps (dev/train/audit only)
# ---------------------------------------------------------------------------

def _ref_merge_intervals(data: List[List[int]]) -> List[List[int]]:
    intervals = sorted((sorted(iv) for iv in data), key=lambda iv: iv[0])
    merged: List[List[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _gen_merge_intervals(rng, size: int) -> List[List[int]]:
    intervals = []
    for _ in range(size):
        a = rng.randint(0, 50)
        b = a + rng.randint(1, 20)
        intervals.append([a, b])
    return intervals


def _ref_total_coverage(data: List[List[int]]) -> int:
    # Self-contained: merge overlapping/touching intervals, then sum coverage.
    intervals = sorted((sorted(iv) for iv in data), key=lambda iv: iv[0])
    merged: List[List[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def _gen_total_coverage(rng, size: int) -> List[List[int]]:
    return _gen_merge_intervals(rng, size)


def _ref_interval_stabbing(data: dict) -> List[int]:
    # data = {"intervals": [[s,e],...], "queries": [q,...]}
    intervals = data["intervals"]
    queries = data["queries"]
    out = []
    for q in queries:
        cnt = sum(1 for s, e in intervals if s <= q <= e)
        out.append(cnt)
    return out


def _gen_interval_stabbing(rng, size: int) -> dict:
    intervals = []
    for _ in range(size):
        a = rng.randint(0, 40)
        b = a + rng.randint(1, 15)
        intervals.append([a, b])
    queries = [rng.randint(0, 60) for _ in range(size)]
    return {"intervals": intervals, "queries": queries}


def _ref_insert_interval(data: dict) -> List[List[int]]:
    # data = {"intervals": [[s,e],...] (sorted, non-overlap), "new": [s,e]}
    intervals = [list(iv) for iv in data["intervals"]]
    new = list(data["new"])
    new[0], new[1] = min(new), max(new)
    merged: List[List[int]] = []
    placed = False
    for s, e in intervals:
        if e < new[0]:
            merged.append([s, e])
        elif new[1] < s:
            if not placed:
                merged.append(new)
                placed = True
            merged.append([s, e])
        else:
            new[0] = min(new[0], s)
            new[1] = max(new[1], e)
    if not placed:
        merged.append(new)
    return merged


def _gen_insert_interval(rng, size: int) -> dict:
    intervals = []
    cur = 0
    for _ in range(size):
        s = cur + rng.randint(0, 5)
        e = s + rng.randint(1, 10)
        intervals.append([s, e])
        cur = e + 1
    new_s = rng.randint(0, cur)
    new_e = new_s + rng.randint(1, 10)
    return {"intervals": intervals, "new": [new_s, new_e]}


def _ref_gaps(data: List[List[int]]) -> List[List[int]]:
    # Self-contained: merge, then return gaps between consecutive merged blocks.
    intervals = sorted((sorted(iv) for iv in data), key=lambda iv: iv[0])
    merged: List[List[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    gaps: List[List[int]] = []
    for i in range(1, len(merged)):
        if merged[i][0] > merged[i - 1][1]:
            gaps.append([merged[i - 1][1], merged[i][0]])
    return gaps


def _gen_gaps(rng, size: int) -> List[List[int]]:
    return _gen_merge_intervals(rng, size)


F2_TEMPLATES: Dict[str, ReferenceImpl] = {
    "F2_merge_intervals": (_ref_merge_intervals, _gen_merge_intervals, ["interval", "sweep", "merge"], "medium"),
    "F2_total_coverage": (_ref_total_coverage, _gen_total_coverage, ["interval", "sweep", "coverage"], "medium"),
    "F2_interval_stabbing": (_ref_interval_stabbing, _gen_interval_stabbing, ["interval", "sweep", "stabbing"], "medium"),
    "F2_insert_interval": (_ref_insert_interval, _gen_insert_interval, ["interval", "sweep", "insert"], "medium"),
    "F2_gaps": (_ref_gaps, _gen_gaps, ["interval", "sweep", "gaps"], "easy"),
}


# ---------------------------------------------------------------------------
# F3_WINDOW_AGG — contiguous window aggregates (dev/train/audit only)
# ---------------------------------------------------------------------------

from collections import deque  # noqa: E402


def _ref_sliding_max(data: dict) -> List[int]:
    # data = {"arr": [...], "k": int}
    arr = data["arr"]
    k = data["k"]
    if k <= 0 or k > len(arr):
        return []
    out: List[int] = []
    dq: deque = deque()
    for i, v in enumerate(arr):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and arr[dq[-1]] <= v:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(arr[dq[0]])
    return out


def _gen_sliding_max(rng, size: int) -> dict:
    k = rng.randint(1, min(5, size))
    return {"arr": [rng.randint(-20, 20) for _ in range(size)], "k": k}


def _ref_sliding_sum(data: dict) -> List[int]:
    arr = data["arr"]
    k = data["k"]
    if k <= 0 or k > len(arr):
        return []
    out: List[int] = []
    window = sum(arr[:k])
    out.append(window)
    for i in range(k, len(arr)):
        window += arr[i] - arr[i - k]
        out.append(window)
    return out


def _gen_sliding_sum(rng, size: int) -> dict:
    k = rng.randint(1, min(5, size))
    return {"arr": [rng.randint(-20, 20) for _ in range(size)], "k": k}


def _ref_longest_subarray_bounded(data: dict) -> int:
    # data = {"arr": [...], "limit": int}; longest subarray where max-min <= limit
    arr = data["arr"]
    limit = data["limit"]
    best = 0
    for i in range(len(arr)):
        mn = mx = arr[i]
        for j in range(i, len(arr)):
            v = arr[j]
            if v < mn:
                mn = v
            if v > mx:
                mx = v
            if mx - mn <= limit:
                best = max(best, j - i + 1)
            else:
                break
    return best


def _gen_longest_subarray_bounded(rng, size: int) -> dict:
    return {"arr": [rng.randint(0, 30) for _ in range(size)], "limit": rng.randint(0, 15)}


F3_TEMPLATES: Dict[str, ReferenceImpl] = {
    "F3_sliding_max": (_ref_sliding_max, _gen_sliding_max, ["window", "aggregate", "monotone"], "medium"),
    "F3_sliding_sum": (_ref_sliding_sum, _gen_sliding_sum, ["window", "aggregate"], "easy"),
    "F3_longest_subarray_bounded": (
        _ref_longest_subarray_bounded,
        _gen_longest_subarray_bounded,
        ["window", "two_pointer"],
        "medium",
    ),
}


# ---------------------------------------------------------------------------
# F4_TREE_FOLD — recursive tree folds (sealed transfer only)
# ---------------------------------------------------------------------------

# Tree representation: [value, left, right] where left/right are None or a tree.


def _ref_tree_sum(data: list) -> int:
    if data is None:
        return 0
    value, left, right = data[0], data[1], data[2]
    return value + _ref_tree_sum(left) + _ref_tree_sum(right)


def _gen_tree_sum(rng, size: int) -> list:
    return _build_random_tree(rng, size)


def _ref_tree_depth(data: list) -> int:
    if data is None:
        return 0
    _, left, right = data[0], data[1], data[2]
    return 1 + max(_ref_tree_depth(left), _ref_tree_depth(right))


def _gen_tree_depth(rng, size: int) -> list:
    return _build_random_tree(rng, size)


def _ref_tree_leaf_count(data: list) -> int:
    if data is None:
        return 0
    value, left, right = data[0], data[1], data[2]
    if left is None and right is None:
        return 1
    return _ref_tree_leaf_count(left) + _ref_tree_leaf_count(right)


def _gen_tree_leaf_count(rng, size: int) -> list:
    return _build_random_tree(rng, size)


def _ref_tree_path_sums(data: list) -> List[int]:
    out: List[int] = []

    def walk(node, acc):
        if node is None:
            return
        value, left, right = node[0], node[1], node[2]
        acc += value
        if left is None and right is None:
            out.append(acc)
        else:
            walk(left, acc)
            walk(right, acc)

    walk(data, 0)
    return out


def _gen_tree_path_sums(rng, size: int) -> list:
    return _build_random_tree(rng, size)


def _build_random_tree(rng, size: int) -> list:
    if size <= 0 or rng.random() < 0.25:
        return None
    value = rng.randint(-20, 20)
    left_size = rng.randint(0, size - 1)
    right_size = size - 1 - left_size
    return [value, _build_random_tree(rng, left_size), _build_random_tree(rng, right_size)]


F4_TEMPLATES: Dict[str, ReferenceImpl] = {
    "F4_tree_sum": (_ref_tree_sum, _gen_tree_sum, ["tree", "fold", "recursion"], "medium"),
    "F4_tree_depth": (_ref_tree_depth, _gen_tree_depth, ["tree", "fold", "recursion"], "medium"),
    "F4_tree_leaf_count": (_ref_tree_leaf_count, _gen_tree_leaf_count, ["tree", "fold", "recursion"], "medium"),
    "F4_tree_path_sums": (_ref_tree_path_sums, _gen_tree_path_sums, ["tree", "fold", "path"], "hard"),
}


# ---------------------------------------------------------------------------
# F5_SEQ_DP — tabulated sequence DP (sealed transfer only)
# ---------------------------------------------------------------------------

def _ref_max_subarray_sum(data: List[int]) -> int:
    best = cur = data[0]
    for v in data[1:]:
        cur = max(v, cur + v)
        best = max(best, cur)
    return best


def _gen_max_subarray_sum(rng, size: int) -> List[int]:
    return [rng.randint(-30, 30) for _ in range(size)]


def _ref_longest_increasing_subseq(data: List[int]) -> int:
    n = len(data)
    dp = [1] * n
    for i in range(n):
        for j in range(i):
            if data[j] < data[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    return max(dp) if dp else 0


def _gen_longest_increasing_subseq(rng, size: int) -> List[int]:
    return [rng.randint(0, 30) for _ in range(size)]


def _ref_min_cost_climb_stairs(data: List[int]) -> int:
    # cost[i] to step on stair i; can start at 0 or 1; pay cost of landed stair
    n = len(data)
    if n == 0:
        return 0
    if n == 1:
        return data[0]
    dp0, dp1 = data[0], data[1]
    for i in range(2, n):
        dp0, dp1 = dp1, data[i] + min(dp0, dp1)
    return min(dp0, dp1)


def _gen_min_cost_climb_stairs(rng, size: int) -> List[int]:
    return [rng.randint(0, 20) for _ in range(size)]


def _ref_coin_change_min(data: dict) -> int:
    # data = {"coins": [...], "amount": int}; min coins, -1 if impossible
    coins = data["coins"]
    amount = data["amount"]
    INF = amount + 1
    dp = [INF] * (amount + 1)
    dp[0] = 0
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a:
                dp[a] = min(dp[a], dp[a - c] + 1)
    return dp[amount] if dp[amount] != INF else -1


def _gen_coin_change_min(rng, size: int) -> dict:
    coins = sorted(rng.sample(range(1, 15), k=rng.randint(2, 4)))
    amount = rng.randint(0, 60)
    return {"coins": coins, "amount": amount}


F5_TEMPLATES: Dict[str, ReferenceImpl] = {
    "F5_max_subarray_sum": (_ref_max_subarray_sum, _gen_max_subarray_sum, ["dp", "sequence", "kadane"], "medium"),
    "F5_lis": (_ref_longest_increasing_subseq, _gen_longest_increasing_subseq, ["dp", "sequence", "lis"], "medium"),
    "F5_min_cost_climb": (_ref_min_cost_climb_stairs, _gen_min_cost_climb_stairs, ["dp", "sequence"], "medium"),
    "F5_coin_change": (_ref_coin_change_min, _gen_coin_change_min, ["dp", "sequence", "coin_change"], "hard"),
}


# ---------------------------------------------------------------------------
# F6_CROSS_FAMILY — cross-family compositions (sealed transfer only)
# ---------------------------------------------------------------------------

def _ref_scan_then_coverage(data: dict) -> int:
    # Self-contained: prefix sums -> intervals between consecutive sums -> union coverage.
    arr = data["arr"]
    prefix = []
    acc = 0
    for v in arr:
        acc += v
        prefix.append(acc)
    intervals = []
    for i in range(len(prefix) - 1):
        a, b = prefix[i], prefix[i + 1]
        intervals.append([min(a, b), max(a, b)])
    # Inline interval-union coverage.
    sorted_iv = sorted((sorted(iv) for iv in intervals), key=lambda iv: iv[0])
    merged: List[List[int]] = []
    for start, end in sorted_iv:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def _gen_scan_then_coverage(rng, size: int) -> dict:
    return {"arr": [rng.randint(-10, 10) for _ in range(size)]}


def _ref_dp_on_tree_leaf_sequence(data: list) -> int:
    # Self-contained: collect leaf values left-to-right, then Kadane max subarray sum.
    leaves: List[int] = []

    def collect(node):
        if node is None:
            return
        value, left, right = node[0], node[1], node[2]
        if left is None and right is None:
            leaves.append(value)
        else:
            collect(left)
            collect(right)

    collect(data)
    if not leaves:
        return 0
    # Inline Kadane max subarray sum.
    best = cur = leaves[0]
    for v in leaves[1:]:
        cur = max(v, cur + v)
        best = max(best, cur)
    return best


def _gen_dp_on_tree_leaf_sequence(rng, size: int) -> list:
    return _build_random_tree(rng, size)


def _ref_window_over_tree_depths(data: list) -> List[int]:
    # data = {"tree": tree, "k": int}; BFS depths level by level, sliding max over
    # the per-level node counts.
    tree = data["tree"]
    k = data["k"]
    # BFS level sizes
    level_sizes: List[int] = []
    frontier = [tree] if tree is not None else []
    while frontier:
        level_sizes.append(len(frontier))
        nxt = []
        for node in frontier:
            _, left, right = node[0], node[1], node[2]
            if left is not None:
                nxt.append(left)
            if right is not None:
                nxt.append(right)
        frontier = nxt
    if k <= 0 or k > len(level_sizes):
        return []
    out: List[int] = []
    for i in range(len(level_sizes) - k + 1):
        out.append(max(level_sizes[i:i + k]))
    return out


def _gen_window_over_tree_depths(rng, size: int) -> dict:
    return {"tree": _build_random_tree(rng, size), "k": rng.randint(1, 4)}


F6_TEMPLATES: Dict[str, ReferenceImpl] = {
    "F6_scan_then_coverage": (
        _ref_scan_then_coverage,
        _gen_scan_then_coverage,
        ["cross", "seq_scan", "interval"],
        "hard",
    ),
    "F6_dp_on_tree_leaf_sequence": (
        _ref_dp_on_tree_leaf_sequence,
        _gen_dp_on_tree_leaf_sequence,
        ["cross", "tree", "dp"],
        "hard",
    ),
    "F6_window_over_tree_depths": (
        _ref_window_over_tree_depths,
        _gen_window_over_tree_depths,
        ["cross", "tree", "window"],
        "hard",
    ),
}


ALL_TEMPLATES: Dict[str, ReferenceImpl] = {}
for _group in (F1_TEMPLATES, F2_TEMPLATES, F3_TEMPLATES, F4_TEMPLATES, F5_TEMPLATES, F6_TEMPLATES):
    ALL_TEMPLATES.update(_group)

FAMILY_OF_TEMPLATE: Dict[str, str] = {}
for tid in F1_TEMPLATES:
    FAMILY_OF_TEMPLATE[tid] = "F1_SEQ_SCAN"
for tid in F2_TEMPLATES:
    FAMILY_OF_TEMPLATE[tid] = "F2_INTERVAL_SWEEP"
for tid in F3_TEMPLATES:
    FAMILY_OF_TEMPLATE[tid] = "F3_WINDOW_AGG"
for tid in F4_TEMPLATES:
    FAMILY_OF_TEMPLATE[tid] = "F4_TREE_FOLD"
for tid in F5_TEMPLATES:
    FAMILY_OF_TEMPLATE[tid] = "F5_SEQ_DP"
for tid in F6_TEMPLATES:
    FAMILY_OF_TEMPLATE[tid] = "F6_CROSS_FAMILY"

DEV_FAMILIES = {"F1_SEQ_SCAN", "F2_INTERVAL_SWEEP", "F3_WINDOW_AGG"}
SEALED_FAMILIES = {"F4_TREE_FOLD", "F5_SEQ_DP", "F6_CROSS_FAMILY"}


def reference_for(template_id: str) -> ReferenceImpl:
    if template_id not in ALL_TEMPLATES:
        raise KeyError(f"unknown template {template_id}")
    return ALL_TEMPLATES[template_id]


def solve_with(template_id: str, data: object) -> object:
    """Run the reference implementation for a template on ``data``."""
    fn, _, _, _ = reference_for(template_id)
    return fn(data)
