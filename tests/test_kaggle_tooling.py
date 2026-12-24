"""Kaggle tooling tests — project skill, MCP config, and REST helpers (no network/GPU)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "tools" / "kaggle"
SKILL = ROOT / ".opencode" / "skills" / "kaggle" / "SKILL.md"
OPENCODE_CONFIG = ROOT / ".opencode" / "opencode.json"
NODE = shutil.which("node")


def _node(*args, env=None):
    if NODE is None:
        pytest.skip("node is not installed")
    proc = subprocess.run(
        [NODE, *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    return proc


def _clean_env():
    env = os.environ.copy()
    env.pop("KAGGLE_API_TOKEN", None)
    env["KAGGLE_ACCESS_TOKEN_FILE"] = str(ROOT / "does-not-exist-access-token")
    return env


def test_skill_has_frontmatter_and_no_committed_token():
    assert SKILL.is_file()
    text = SKILL.read_text(encoding="utf-8")
    front = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert front is not None, "SKILL.md must start with YAML frontmatter"
    assert re.search(r"^name:\s*kaggle\s*$", front.group(1), re.MULTILINE)
    assert re.search(r"^description:\s*\S+", front.group(1), re.MULTILINE)
    # Placeholder only — no real-looking KGAT token literal in the repo.
    assert re.search(r"KGAT_[A-Za-z0-9]{8,}", text) is None
    # Files referenced by the skill exist at the documented repo-relative paths.
    for rel in (
        "tools/kaggle/kaggle-api.mjs",
        "tools/kaggle/poll-and-get.mjs",
        "tools/kaggle/gpu-notebook.ipynb",
        "tools/kaggle/README.md",
        ".opencode/opencode.json",
    ):
        assert (ROOT / rel).is_file(), f"skill references missing {rel}"


def test_project_mcp_config_declares_kaggle_without_secret():
    raw = OPENCODE_CONFIG.read_text(encoding="utf-8")
    assert re.search(r"KGAT_[A-Za-z0-9]{8,}", raw) is None
    config = json.loads(raw)
    server = config["mcp"]["servers"]["kaggle"]
    assert server["type"] == "local"
    command = server["command"]
    assert command[0] == "npx"
    assert "mcp-remote" in command
    assert "https://www.kaggle.com/mcp" in command
    assert server["environment"]["KAGGLE_API_TOKEN"] == "{env:KAGGLE_API_TOKEN}"


def test_gpu_notebook_is_valid_nbformat4():
    nb = json.loads((KAGGLE_DIR / "gpu-notebook.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and nb["cells"]
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells
    source = "".join(code_cells[0]["source"])
    assert "torch.cuda.device_count()" in source
    assert code_cells[0]["outputs"] == []


def test_node_helpers_pass_syntax_check():
    for script in ("kaggle-api.mjs", "poll-and-get.mjs"):
        proc = _node("--check", KAGGLE_DIR / script)
        assert proc.returncode == 0, proc.stderr


def test_push_dry_run_embeds_valid_notebook_json_without_token():
    proc = _node(
        KAGGLE_DIR / "kaggle-api.mjs",
        "push",
        "demo-user/gpu-check",
        "--dry-run",
        env=_clean_env(),
    )
    assert proc.returncode == 0, proc.stderr
    req = json.loads(proc.stdout)
    assert req["method"] == "POST"
    assert req["url"] == "https://www.kaggle.com/api/v1/kernels/push"
    body = req["body"]
    assert body["slug"] == "demo-user/gpu-check"
    assert body["language"] == "python"
    assert body["kernelType"] == "notebook"
    assert body["isPrivate"] is True
    assert body["enableGpu"] is True
    assert body["enableInternet"] is True
    assert isinstance(body["text"], str) and body["text"].lstrip().startswith("{")
    notebook = json.loads(body["text"])
    expected = json.loads((KAGGLE_DIR / "gpu-notebook.ipynb").read_text(encoding="utf-8"))
    assert notebook == expected


def test_push_rejects_invalid_slug():
    proc = _node(
        KAGGLE_DIR / "kaggle-api.mjs", "push", "not-a-slug", "--dry-run", env=_clean_env()
    )
    assert proc.returncode != 0
    assert "USERNAME/KERNEL-SLUG" in proc.stderr


def test_push_rejects_plain_python_source(tmp_path):
    bad = tmp_path / "plain.py"
    bad.write_text("import torch\nprint(torch.cuda.device_count())\n", encoding="utf-8")
    proc = _node(
        KAGGLE_DIR / "kaggle-api.mjs",
        "push",
        "demo-user/gpu-check",
        "--notebook",
        bad,
        "--dry-run",
        env=_clean_env(),
    )
    assert proc.returncode != 0
    assert "not valid .ipynb JSON" in proc.stderr


def test_status_and_output_dry_run_parse_kernel_ref():
    for ref_args in (["demo-user/gpu-check"], ["demo-user", "gpu-check"]):
        for cmd, endpoint in (("status", "status"), ("output", "output")):
            proc = _node(
                KAGGLE_DIR / "kaggle-api.mjs",
                cmd,
                *ref_args,
                "--dry-run",
                env=_clean_env(),
            )
            assert proc.returncode == 0, proc.stderr
            req = json.loads(proc.stdout)
            assert req["method"] == "GET"
            assert (
                req["url"]
                == f"https://www.kaggle.com/api/v1/kernels/{endpoint}?userName=demo-user&kernelSlug=gpu-check"
            )


def test_files_and_download_dry_run():
    proc = _node(
        KAGGLE_DIR / "kaggle-api.mjs",
        "files",
        "demo-user/gpu-check",
        "--page-size",
        "50",
        "--dry-run",
        env=_clean_env(),
    )
    assert proc.returncode == 0, proc.stderr
    req = json.loads(proc.stdout)
    assert req["url"].endswith("/kernels/files?userName=demo-user&kernelSlug=gpu-check&pageSize=50")

    proc = _node(
        KAGGLE_DIR / "kaggle-api.mjs",
        "download",
        "demo-user/gpu-check",
        "--dry-run",
        env=_clean_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["url"].endswith("/kernels/output/download/demo-user/gpu-check")

    proc = _node(
        KAGGLE_DIR / "kaggle-api.mjs",
        "download",
        "demo-user/gpu-check",
        "--file",
        "logs/ledger.json",
        "--dry-run",
        env=_clean_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["url"].endswith(
        "/kernels/output/download/demo-user/gpu-check/logs/ledger.json"
    )


def test_poll_dry_run_resolves_ref_and_limits():
    proc = _node(
        KAGGLE_DIR / "poll-and-get.mjs",
        "demo-user/gpu-check",
        "--interval-ms",
        "25",
        "--max-polls",
        "3",
        "--dry-run",
        env=_clean_env(),
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["userName"] == "demo-user"
    assert plan["kernelSlug"] == "gpu-check"
    assert plan["intervalMs"] == 25
    assert plan["maxPolls"] == 3
    assert "userName=demo-user&kernelSlug=gpu-check" in plan["statusUrl"]


def test_poll_rejects_invalid_ref_without_token():
    proc = _node(KAGGLE_DIR / "poll-and-get.mjs", env=_clean_env())
    assert proc.returncode != 0
