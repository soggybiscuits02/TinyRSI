"""ARDIV-Compose verification.

Uses the existing deterministic sandboxed oracle (subprocess isolation) plus
differential fuzzing against the hand-written reference implementation. A
candidate passes only if it matches the oracle on every public/hidden test AND
matches the reference on every fuzz input.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Tuple

from tinyrsi.verification.deterministic_oracle.oracle import extract_python_code, verify_python

from .dsl import solve_with


def _build_test_calls(entry_point: str, tests: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """Build (imports, test_list) for verify_python from a list of test dicts.

    Each test dict: {"input": data, "expected": result}.
    The test list calls the entry point and asserts equality with expected.
    """
    imports: List[str] = ["import json"]
    lines: List[str] = []
    for i, test in enumerate(tests):
        inp = json.dumps(test["input"])
        expected = json.dumps(test["expected"])
        lines.append(f"_out_{i} = {entry_point}(json.loads({inp!r}))")
        lines.append(f"_exp_{i} = json.loads({expected!r})")
        lines.append(f"assert _out_{i} == _exp_{i}, (\"test {i}\", _out_{i}, _exp_{i})")
    return imports, lines


def verify_candidate(
    candidate_text: str,
    task: Dict[str, Any],
    template_id: str | None = None,
    seed: int | None = None,
    size: int | None = None,
    fuzz_inputs: List[Any] | None = None,
    fuzz_count: int = 25,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Verify a candidate solution against a task.

    Returns a dict with keys:
      ok, verdict, extract_ok, public_ok, hidden_ok, differential_ok,
      tests_run, failures (list of str), extracted_code.
    """
    if template_id is None:
        template_id = task.get("metadata", {}).get("template_id")
    if seed is None:
        seed = task.get("metadata", {}).get("seed", 0)
    if size is None:
        size = task.get("metadata", {}).get("size", 12)

    result: Dict[str, Any] = {
        "ok": False,
        "verdict": "FAIL",
        "extract_ok": False,
        "public_ok": False,
        "hidden_ok": False,
        "differential_ok": False,
        "tests_run": 0,
        "failures": [],
        "extracted_code": "",
    }

    entry_point = task["entry_point"]
    extracted = extract_python_code(candidate_text)
    result["extracted_code"] = extracted
    if not extracted:
        result["verdict"] = "ExtractionError: no code block found"
        return result
    result["extract_ok"] = True

    # Combine public and hidden tests into the oracle payload.
    all_tests = list(task.get("public_tests", [])) + list(task.get("hidden_tests", []))
    imports, test_lines = _build_test_calls(entry_point, all_tests)
    full_source = extracted + "\n" + "\n".join(test_lines)

    ok, msg = verify_python(full_source, imports, [], timeout_s=timeout_s)
    result["tests_run"] = len(all_tests)
    if not ok:
        result["verdict"] = f"OracleError: {msg}"
        result["failures"].append(msg)
        return result

    result["public_ok"] = True
    result["hidden_ok"] = True

    # Differential fuzz against the reference implementation.
    rng = random.Random(seed + 99991)
    if fuzz_inputs is None:
        gen = ALL_GENERATORS[template_id]
        fuzz_inputs = [gen(rng, size) for _ in range(fuzz_count)]

    for fuzz_data in fuzz_inputs:
        try:
            expected = solve_with(template_id, fuzz_data)
        except Exception as e:  # pragma: no cover — reference must not fail
            result["failures"].append(f"ReferenceError: {type(e).__name__}: {e}")
            result["differential_ok"] = False
            result["verdict"] = f"ReferenceError: {type(e).__name__}: {e}"
            return result

        call_source = f"_r = {entry_point}(json.loads({json.dumps(fuzz_data)!r}))\nassert _r == json.loads({json.dumps(expected)!r})"
        src = extracted + "\n" + call_source
        fuzz_ok, fuzz_msg = verify_python(src, ["import json"], [], timeout_s=timeout_s)
        result["tests_run"] += 1
        if not fuzz_ok:
            result["differential_ok"] = False
            result["failures"].append(f"DifferentialError on fuzz input {fuzz_data}: {fuzz_msg}")
            result["verdict"] = f"DifferentialError: {fuzz_msg}"
            return result

    result["differential_ok"] = True
    result["ok"] = True
    result["verdict"] = "PASS"
    return result


# Lazily import generators to avoid circularity.
ALL_GENERATORS: Dict[str, Any] = {}


def _register_generators() -> None:
    from .generator import TEMPLATE_GENERATORS  # noqa: PLC0415

    ALL_GENERATORS.update(TEMPLATE_GENERATORS)


_register_generators()
