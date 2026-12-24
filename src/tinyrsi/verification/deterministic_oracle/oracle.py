"""Deterministic oracle — sandboxed code execution (Plane 3, immutable).

Untrusted candidate code is NEVER exec'd in the training process.
Each verification runs in a subprocess with a hard timeout.
See docs/governance.md §1 rule 5 and docs/kaggle_guide.md §5.
"""

from __future__ import annotations

import multiprocessing
from typing import Tuple


def _exec_worker(code_str: str, test_imports: list, test_list: list, q) -> None:
    try:
        ns: dict = {}
        setup = "\n".join(test_imports) if test_imports else ""
        full_src = f"{setup}\n{code_str}\n" + "\n".join(test_list)
        exec(compile(full_src, "<sandbox>", "exec"), ns, ns)
        q.put((True, "PASS"))
    except Exception as e:  # noqa: BLE001 — oracle must capture all candidate failures
        q.put((False, f"{type(e).__name__}: {e}"))


def verify_python(
    code_str: str,
    test_imports: list,
    test_list: list,
    timeout_s: float = 3.0,
) -> Tuple[bool, str]:
    """Verify candidate code against unit tests in an isolated subprocess."""
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_exec_worker, args=(code_str, test_imports, test_list, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return False, "TimeoutError: exceeded execution limit"
    if not q.empty():
        return q.get()
    return False, "RuntimeError: process exited without result"


def extract_python_code(text: str) -> str:
    """Extract the first python fenced block (or raw text) from model output."""
    if "```python" in text:
        return text.split("```python")[-1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[-1].split("```")[0].strip()
    return text.strip()
