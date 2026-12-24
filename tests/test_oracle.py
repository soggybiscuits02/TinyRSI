"""Oracle unit tests — must pass without GPU (subprocess isolation only)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tinyrsi.verification.deterministic_oracle.oracle import extract_python_code, verify_python


def test_verify_pass():
    ok, msg = verify_python("def add(a, b):\n    return a + b", [], ["assert add(1, 2) == 3"])
    assert ok, msg


def test_verify_fail():
    ok, msg = verify_python("def add(a, b):\n    return a - b", [], ["assert add(1, 2) == 3"])
    assert not ok and "AssertionError" in msg


def test_verify_timeout():
    ok, msg = verify_python("while True:\n    pass", [], ["assert True"], timeout_s=1.0)
    assert not ok and "Timeout" in msg


def test_extract_code():
    assert extract_python_code("Here:\n```python\nx = 1\n```\ndone") == "x = 1"
    assert extract_python_code("plain text") == "plain text"
