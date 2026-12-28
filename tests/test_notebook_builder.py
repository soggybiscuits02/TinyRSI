"""Tests for the canonical Kaggle notebook source and its .ipynb build."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "kaggle_v0_bootstrap.py"
IPYNB = ROOT / "notebooks" / "kaggle_v0_bootstrap.ipynb"
BUILDER = ROOT / "scripts" / "build_kaggle_notebook.py"


def _source_tree():
    source = SRC.read_text(encoding="utf-8")
    return source, ast.parse(source)


def _function_node(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _assignment_value(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"missing assignment {name}")


def _exec_nodes(nodes, ns):
    mod = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), "<notebook-source>", "exec"), ns)
    return ns


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_kaggle_notebook", BUILDER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_source_compiles_and_has_pinned_defaults():
    source = SRC.read_text(encoding="utf-8")
    compile(source, str(SRC), "exec")
    assert "RUN_GENERATIONS = 2" in source
    assert 'BASE_MODEL_ID = "Qwen/Qwen3-4B"' in source
    assert 'QUANT_TYPE = "nf4"' in source
    assert 'ATTENTION = "sdpa"' in source
    assert "DOUBLE_QUANT = True" in source
    # Phase 1.5b drift-control defaults.
    assert "LR = 5e-5" in source
    assert "WEIGHT_DECAY = 0.1" in source
    assert "LAM_BASE = 0.01" in source
    assert "ON_POLICY_REPLAY_TARGET = 40" in source
    assert "MAX_NEW_TOKENS_REPAIR = 768" in source
    assert "TEMPERATURE_REPAIR = 0.4" in source
    assert 'ACTIONS = ["FISHER_REPAIR_OLORA"]' in source


def test_generated_notebook_is_valid_and_matches_builder():
    nb = json.loads(IPYNB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 8
    for i, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] == "code"
        assert cell["outputs"] == []
        compile("".join(cell["source"]), f"cell-{i}", "exec")

    builder = _load_builder()
    expected = builder.source_to_notebook(SRC.read_text(encoding="utf-8"))
    assert json.loads(IPYNB.read_text(encoding="utf-8")) == expected


def test_notebook_contains_full_e0_to_e3_stack():
    nb = json.loads(IPYNB.read_text(encoding="utf-8"))
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    for needle in (
        "build_evalplus_splits",
        "manifest_sha256",
        "_check_disjoint",
        "verify_evalplus",
        "_oracle_selftest",
        "BitsAndBytesConfig",
        "float16",
        "canonical_solution",
        "entry_point",
        "mine_asymmetric_frontier",
        "ENABLE_THINKING_MINING",
        "_cosine_lr_schedule",
        "cand_select_tasks",
        "best_cand_select_pass1",
        "paired_bootstrap_delta",
        "train_orthogonal_lora",
        "gradient_checkpointing_kwargs=gc_kwargs",
        "peft_model.train()",
        "MetaControllerUCB",
        "sealed_final",
    ):
        assert needle in text, f"missing {needle}"


def test_builder_keeps_cells_separate(tmp_path):
    builder = _load_builder()
    nb = builder.source_to_notebook("# %% Cell 1\nx = 1\n# %% Cell 2\ny = 2\n")
    assert len(nb["cells"]) == 2
    assert "".join(nb["cells"][0]["source"]).strip() == "x = 1"
    assert "".join(nb["cells"][1]["source"]).strip() == "y = 2"


def test_json_codec_roundtrips_complex_tuples_sets_and_bytes(tmp_path):
    _, tree = _source_tree()
    ns = _exec_nodes(
        [
            _function_node(tree, "_json_pack"),
            _function_node(tree, "json_object_hook"),
            _function_node(tree, "save_json_atomic"),
            _function_node(tree, "load_json_file"),
        ],
        {"json": json, "os": __import__("os")},
    )
    obj = {
        "z": complex(1, 2),
        "nest": [complex(-0.0, -1.0), 3.5],
        "s": {1, 2},
        "b": b"\x00\x01",
        "t": (1, (2, 3), complex(4, 5)),
        "dict": {"tuple_key_values": [(("a", 1), {"nested": (True, None)})]},
    }
    path = tmp_path / "sub" / "obj.json"
    ns["save_json_atomic"](str(path), obj)
    back = ns["load_json_file"](str(path))
    assert back["z"] == complex(1, 2)
    assert back["nest"][0] == complex(-0.0, -1.0) and back["nest"][1] == 3.5
    assert back["s"] == {1, 2}
    assert back["b"] == b"\x00\x01"
    assert back["t"] == (1, (2, 3), complex(4, 5))
    assert isinstance(back["t"], tuple) and isinstance(back["t"][1], tuple)
    assert back["dict"] == {"tuple_key_values": [(("a", 1), {"nested": (True, None)})]}
    assert isinstance(back["dict"]["tuple_key_values"][0][0], tuple)


def _oracle_namespace(tree):
    return _exec_nodes(
        [_function_node(tree, "_json_pack"), _function_node(tree, "json_object_hook")],
        {"json": json},
    )


def _run_worker(worker, ns, code, task):
    payload = json.dumps(ns["_json_pack"]({"code": code, "task": task, "timeout_s": 5.0}))
    proc = subprocess.run(
        [sys.executable, "-I", "-c", worker],
        input=payload,
        capture_output=True,
        text=True,
        timeout=20,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, proc.stderr
    return json.loads(lines[-1]), proc.returncode


def test_oracle_worker_handles_complex_tuples_noise_and_special_oracles():
    _, tree = _source_tree()
    worker = _assignment_value(tree, "_ORACLE_WORKER")
    ns = _oracle_namespace(tree)

    task = {
        "source": "mbppplus",
        "entry_point": "square",
        "canonical_solution": "def square(z):\n    return z * z",
        "base_input": [[1 + 2j]],
        "plus_input": [[0.5j], [-1e-100j]],
        "atol": 1e-6,
    }
    res_ok, rc_ok = _run_worker(worker, ns, "def square(z):\n    print('noise')\n    return z ** 2", task)
    assert res_ok["ok"] is True and rc_ok == 0, res_ok
    res_bad, rc_bad = _run_worker(worker, ns, "def square(z):\n    return z", task)
    assert res_bad["ok"] is False and "AssertionError" in res_bad["err"] and rc_bad == 1, res_bad
    res_missing, rc_missing = _run_worker(worker, ns, "def other(z):\n    return z * z", task)
    assert res_missing["ok"] is False and "MissingEntryPoint" in res_missing["err"] and rc_missing == 1, res_missing

    # Tuple inputs must stay tuples through the payload (Mbpp/580, 720, 106).
    ttask = {
        "source": "mbppplus",
        "entry_point": "add_tuple",
        "canonical_solution": "def add_tuple(t, d):\n    return t + (d,)",
        "base_input": [[(1, 2), {"a": 3}]],
        "plus_input": [[(4,), {}]],
        "atol": 0.0,
    }
    res_t, rc_t = _run_worker(worker, ns, "def add_tuple(t, d):\n    return t + (d,)", ttask)
    assert res_t["ok"] is True and rc_t == 0, res_t
    res_list, rc_list = _run_worker(worker, ns, "def add_tuple(t, d):\n    return list(t) + [d]", ttask)
    assert res_list["ok"] is False and rc_list == 1, res_list

    # NOT_NONE special oracle: re.Match identity must not fail valid regex output.
    ntask = {
        "source": "mbppplus",
        "entry_point": "text_match_three",
        "canonical_solution": "import re\ndef text_match_three(text):\n    return re.search('ab{3}?', text)",
        "base_input": [["abbb"]],
        "plus_input": [["xyz"]],
        "atol": 0.0,
    }
    res_n, rc_n = _run_worker(worker, ns, "import re\ndef text_match_three(text):\n    return re.search('ab{3}?', text)", ntask)
    assert res_n["ok"] is True and rc_n == 0, res_n
    res_none, rc_none = _run_worker(worker, ns, "def text_match_three(text):\n    return None", ntask)
    assert res_none["ok"] is False and rc_none == 1, res_none

    # sum_div special oracle accepts 0; are_equivalent accepts any callable result.
    stask = {
        "source": "mbppplus",
        "entry_point": "sum_div",
        "canonical_solution": "def sum_div(n):\n    return n",
        "base_input": [[6]],
        "plus_input": [[12]],
        "atol": 0.0,
    }
    res_zero, rc_zero = _run_worker(worker, ns, "def sum_div(n):\n    return 0", stask)
    assert res_zero["ok"] is True and rc_zero == 0, res_zero

    # HumanEval/32 find_zero: generic atol comparison (EvalPlus 0.2.1's _poly assert
    # rejects canonical itself on 5 release inputs, so it is intentionally omitted).
    htask = {
        "source": "humanevalplus",
        "entry_point": "find_zero",
        "prompt": "def find_zero(xs):\n",
        "canonical_solution": "    return 0.5\n",
        "base_input": [[[1, 2]]],
        "plus_input": [[[-1, 2]]],
        "atol": 1e-4,
    }
    res_fz, rc_fz = _run_worker(worker, ns, "def find_zero(xs):\n    return 0.5", htask)
    assert res_fz["ok"] is True and rc_fz == 0, res_fz
    res_fz_bad, rc_fz_bad = _run_worker(worker, ns, "def find_zero(xs):\n    return 0.6", htask)
    assert res_fz_bad["ok"] is False and rc_fz_bad == 1, res_fz_bad


def test_input_list_normalization_and_task_timeouts():
    _, tree = _source_tree()
    ns = _exec_nodes(
        [_function_node(tree, "_as_input_list"), _function_node(tree, "_task_timeout_s")],
        {},
    )
    norm = ns["_as_input_list"]
    assert norm([[1]]) == [[1]]
    assert norm({}) == []
    assert norm(None) == []
    timeout = ns["_task_timeout_s"]
    assert timeout({}) == 300.0
    assert timeout({"ref_time_s": 0.01}) == 3.0
    assert timeout({"ref_time_s": 1.0}) == pytest.approx(4.5)
    assert timeout({"ref_time_s": 15.5}) == pytest.approx(48.0)
    assert timeout({"ref_time_s": 20.0}) == pytest.approx(61.5)
    assert timeout({"ref_time_s": 100.0}) == 300.0


def test_reference_solution_makes_humaneval_and_mbpp_runnable():
    _, tree = _source_tree()
    ns = _exec_nodes([_function_node(tree, "reference_solution")], {})
    ref = ns["reference_solution"]
    he = {"source": "humanevalplus", "prompt": "def f(x):\n", "canonical_solution": "    return x\n"}
    assert ref(he) == "def f(x):\n\n    return x\n"
    mbpp = {"source": "mbppplus", "prompt": "ignored", "canonical_solution": "def g():\n    return 1"}
    assert ref(mbpp) == "def g():\n    return 1"
    # 563-task evalplus 0.2.1 manifest is pinned to the verified hash.
    _, tree = _source_tree()
    assert _assignment_value(tree, "EXPECTED_MANIFEST_SHA256") == (
        "4222cf4430b8870194ffcfb8d023e46f797c7629e7e6e2cb9c2a27f75b3256b4"
    )
    source = SRC.read_text(encoding="utf-8")
    assert 'reference_solution(t)' in source
    assert 'Cached splits manifest mismatch' in source


def test_promo_batch_partition_is_disjoint_and_exhaustive():
    _, tree = _source_tree()
    ns = _exec_nodes([_function_node(tree, "_promo_batch_sizes")], {})
    sizes = ns["_promo_batch_sizes"](170, 4)
    assert sizes == [43, 43, 42, 42] and sum(sizes) == 170
    assert ns["_promo_batch_sizes"](170, 1) == [170]
    assert ns["_promo_batch_sizes"](563, 4) == [141, 141, 141, 140]


def test_split_manifest_promo_batches_scale_to_generations():
    # E0 no longer consumes a promo batch: 1 generation gets all 170 tasks,
    # 2 generations get 85/85 (instead of 43/43/42/42 in v3).
    _, tree = _source_tree()
    ns = _exec_nodes(
        [_function_node(tree, "_promo_batch_sizes"), _function_node(tree, "_split_manifest")],
        {"RUN_GENERATIONS": 1, "_manifest_hash": lambda splits: "hash"},
    )
    splits = {
        "dev_diag": [{} for _ in range(200)],
        "promo_gate": [{} for _ in range(170)],
        "sealed_final": [{} for _ in range(103)],
    }
    m1 = ns["_split_manifest"](splits, 42)
    assert m1["promo_batches"] == 1 and m1["promo_batch_sizes"] == [170]
    ns["RUN_GENERATIONS"] = 2
    m2 = ns["_split_manifest"](splits, 42)
    assert m2["promo_batches"] == 2 and m2["promo_batch_sizes"] == [85, 85]
    assert m2["promo_total"] == 170 and sum(m2["promo_batch_sizes"]) == 170


def test_cosine_schedule_warms_up_then_single_decay():
    _, tree = _source_tree()
    ns = _exec_nodes([_function_node(tree, "_cosine_lr_schedule")], {"math": math})
    sched = ns["_cosine_lr_schedule"]
    assert sched(1e-4, 0, 100, 10) == pytest.approx(1e-5)
    assert sched(1e-4, 9, 100, 10) == pytest.approx(1e-4)
    assert sched(1e-4, 55, 100, 10) == pytest.approx(5e-5, rel=1e-6)
    assert sched(1e-4, 99, 100, 10) < 1e-6
    assert sched(1e-4, 100, 100, 10) == pytest.approx(0.0, abs=1e-12)
    assert sched(1e-4, 150, 100, 10) == pytest.approx(0.0, abs=1e-12)


def test_phase_1p5_bugfix_invariants():
    source = SRC.read_text(encoding="utf-8")
    assert "evalplus==0.2.1" in source
    assert source.index("def save_json_atomic") < source.index("def build_evalplus_splits")
    assert "rep_outs = generate_prompts_sharded(" in source
    assert "shutil.rmtree(out_dir)" not in source
    assert "promo_gate_skipped" in source
    assert "beat_parent_cand_select" in source
    assert "PROMO_BATCH_SIZE " not in source
    assert "promo_batch_sizes" in source
    assert "canonical = reference_solution(t)" in source
    assert 'reference_solution(t)' in source and "EXPECTED_MANIFEST_SHA256" in source
    # Oracle hardening invariants (tuple/complex preservation, special oracles, timeouts).
    assert '"__tuple__"' in source and '"__complex__"' in source
    assert "_MBPP_NOT_NONE" in source and "def _poly" not in source
    assert "find_zero polynomial value" not in source
    assert 't["ref_time_s"]' in source and "_task_timeout_s" in source
    assert "default=json_default" not in source
    # Full-run kernels can skip the measured canonical pass once smoke proved it;
    # the pinned manifest hash is still enforced by build_evalplus_splits.
    assert "RUN_CANONICAL_SELF_TEST" in source and "EXPECTED_MANIFEST_SHA256" in source
    assert "summarize_error_taxonomy" in source and '"error_taxonomy": err_taxonomy' in source


def test_error_taxonomy_buckets_failures_and_omits_passed():
    _, tree = _source_tree()
    ns = _exec_nodes([_function_node(tree, "summarize_error_taxonomy")], {})
    tax = ns["summarize_error_taxonomy"](
        [
            {"ok": True, "err": ""},
            {"ok": False, "err": "AssertionError on input[0]=[1]: expected 2, got 3"},
            {"ok": False, "err": "AssertionError on input[2]=[4]: expected 5, got 6"},
            {"ok": False, "err": "MissingEntryPoint: function `foo` not defined"},
            {"ok": False, "err": "TimeoutError: exceeded execution limit"},
            {"ok": False, "err": "NameError: name 'x' is not defined"},
            {"ok": False, "err": "OracleOutputError: worker produced no JSON verdict"},
        ]
    )
    assert tax == {
        "AssertionError": 2,
        "MissingEntryPoint": 1,
        "TimeoutError": 1,
        "OracleOutputError": 1,
        "NameError": 1,
    }
    assert ns["summarize_error_taxonomy"]([{"ok": True, "err": ""}]) == {}


def test_embedded_v10_ref_times_populate_missing_task_timeouts():
    _, tree = _source_tree()
    timings = _assignment_value(tree, "REF_TIME_S_BY_TASK")
    assert len(timings) == 563 and len(set(timings)) == 563
    assert all(isinstance(v, (int, float)) and v > 0 for v in timings.values())
    assert timings["Mbpp/599"] == pytest.approx(31.7472)
    assert timings["HumanEval/139"] == pytest.approx(4.9025)

    ns = _exec_nodes(
        [_function_node(tree, "_apply_known_ref_times")],
        {"REF_TIME_S_BY_TASK": {"Mbpp/599": 31.7472}},
    )
    splits = {
        "dev_diag": [
            {"task_id": "Mbpp/599"},
            {"task_id": "HumanEval/0", "ref_time_s": 0.25},
            {"task_id": "Unknown"},
        ]
    }
    assert ns["_apply_known_ref_times"](splits) == 1
    rows = splits["dev_diag"]
    assert rows[0]["ref_time_s"] == pytest.approx(31.7472)
    assert rows[1]["ref_time_s"] == pytest.approx(0.25)
    assert "ref_time_s" not in rows[2]


def test_generate_prompts_sharded_preserves_order_and_uses_both_models():
    _, tree = _source_tree()
    nodes = [
        _function_node(tree, "_model_device"),
        _function_node(tree, "_generate_one_model"),
        _function_node(tree, "_generate_one_model_inner"),
        _function_node(tree, "generate_prompts_sharded"),
    ]
    fake_torch = SimpleNamespace(
        device=lambda value: SimpleNamespace(type="cpu", value=value),
        cuda=SimpleNamespace(is_available=lambda: False),
    )

    def fake_generate_batch(model, prompts, max_new_tokens=512, temperature=0.7, top_p=0.9, enable_thinking=False):
        return [f"{model.name}:{p}" for p in prompts], len(prompts)

    ns = _exec_nodes(
        nodes,
        {
            "torch": fake_torch,
            "DEVICE": "cuda:0",
            "ThreadPoolExecutor": __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor,
            "generate_batch": fake_generate_batch,
        },
    )
    shard = ns["generate_prompts_sharded"]
    models = [SimpleNamespace(name="m0", device="cpu"), SimpleNamespace(name="m1", device="cpu")]
    prompts = ["p0", "p1", "p2", "p3", "p4"]
    out = shard(models, prompts, batch_size=4, max_new_tokens=8, temperature=0.7, enable_thinking=True)
    assert out == ["m0:p0", "m0:p1", "m0:p2", "m1:p3", "m1:p4"]
    assert shard(models[:1], prompts, batch_size=2, max_new_tokens=8, temperature=0.7) == [f"m0:{p}" for p in prompts]
    # Models without a .device attribute (e.g. PEFT wrappers) or reporting meta
    # fall back to the first non-meta parameter device.
    no_dev = SimpleNamespace(name="m3", parameters=lambda: [SimpleNamespace(device="cpu")])
    assert shard(no_dev, ["p0"], batch_size=2, max_new_tokens=8, temperature=0.7) == ["m3:p0"]


def test_training_enables_gradient_checkpointing_in_train_mode():
    source = SRC.read_text(encoding="utf-8")
    assert "activation_checkpointing_kwargs" not in source
    assert "gradient_checkpointing_kwargs=gc_kwargs" in source
    get_i = source.index("peft_model = get_peft_model(model, lora_cfg)")
    train_i = source.index("peft_model.train()", get_i)
    loop_i = source.index("for ep in range(epochs):", get_i)
    assert get_i < train_i < loop_i
    assert 'gc_layers = [m for m in peft_model.modules() if getattr(m, "gradient_checkpointing", False)]' in source
    assert "if not gc_layers:" in source and "refusing to train" in source
    assert "del out, task_loss, orth_loss, base_drift, raw_loss, loss" in source
    # Phase 1.5b: drift control + retention-aware epoch selection are wired in.
    assert "weight_decay=weight_decay" in source
    assert "lam_base * base_drift" in source
    assert "lora_base_drift(peft_model)" in source
    assert "retention_tasks" in source and "_epoch_selection_score" in source
    # All phases free both GPUs' cached blocks through the shared helper.
    assert "del base_model\nclear_cuda_cache()" in source
    assert "mining_models.clear()" in source and "clear_cuda_cache()" in source
    # Training logs true per-epoch peak training VRAM (eval peaks excluded).
    assert "torch.cuda.reset_peak_memory_stats(0)" in source
    assert "cuda_peak_mem_mb(0)" in source
    ep_loop_i = source.index("for ep in range(epochs):", get_i)
    ep_train_i = source.index("peft_model.train()", ep_loop_i)
    assert "torch.cuda.reset_peak_memory_stats(0)" in source[ep_loop_i:ep_train_i]
    assert "train_peak_alloc_mb = max(train_peak_alloc_mb, peak_alloc_mb)" in source
    assert '"peak_cuda_allocated_mb": round(train_peak_alloc_mb, 1) if train_peak_alloc_mb > 0 else None' in source
    assert '"peak_cuda_reserved_mb": round(train_peak_reserved_mb, 1) if train_peak_reserved_mb > 0 else None' in source


def test_mine_asymmetric_frontier_unpacks_generate_batch_tuple_and_tracks_truncation():
    _, tree = _source_tree()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "extend":
            arg = node.args[0] if node.args else None
            assert not (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "generate_batch"), (
                "generate_batch returns (texts, n_tokens); unpack it before extend()"
            )

    tasks = [
        {"task_id": "Mbpp/1", "prompt": "problem 1", "entry_point": "f"},
        {"task_id": "Mbpp/2", "prompt": "problem 2", "entry_point": "g"},
    ]
    calls = {"stage_b": 0}

    def fake_generate_batch(model, prompts, max_new_tokens=512, temperature=0.7, top_p=0.9, enable_thinking=False):
        n = len(prompts)
        if not enable_thinking and abs(temperature - 0.4) < 1e-9:
            # Stage C: concise non-thinking repair.
            assert max_new_tokens == 768
            calls["stage_c"] = calls.get("stage_c", 0) + 1
            return ["Diagnosis: off by one.\n```python\ngood_repair\n```"] * n, n * 20
        if not enable_thinking:
            assert temperature == 0.0
            return ["bad_stage_a", "bad_stage_a2"][:n], n * 10
        calls["stage_b"] += 1
        if calls["stage_b"] == 1:
            return [
                "thinking  </think>\n```python\ngood_solution\n```",
                "thinking  </think>\n```python\nbad_loss\n```",
            ][:n], n * 30
        return ["TRUNCATED_THINK"] * n, n * 5

    def fake_extract(text, require_end_think=False):
        if not isinstance(text, str):
            return text.strip()  # mirrors the real AttributeError on a tuple/list leak
        if "</think>" in text:
            text = text.split("</think>")[-1]
        elif require_end_think:
            return ""
        if "```python" in text:
            return text.split("```python")[-1].split("```")[0].strip()
        return text.strip()

    def fake_verify(code, task):
        ok = "good" in code
        return ok, "" if ok else "AssertionError: mismatch"

    def fake_shard(models, prompts, batch_size, max_new_tokens, temperature, enable_thinking=False, raw_prompts=False):
        if raw_prompts:
            assert len(prompts) == 1
            return ["print('still_bad')"] * len(prompts)
        # Single-model fake path; mirrors generate_prompts_sharded output ordering.
        return fake_generate_batch(models, prompts, max_new_tokens, temperature, enable_thinking=enable_thinking)[0]

    ns = _exec_nodes(
        [_function_node(tree, "mine_asymmetric_frontier")],
        {
            "time": __import__("time"),
            "MAX_NEW_TOKENS_SOLVE": 512,
            "MAX_NEW_TOKENS_THINK": 2048,
            "MAX_NEW_TOKENS_REPAIR": 768,
            "TEMPERATURE_SOLVE": 0.7,
            "TEMPERATURE_REPAIR": 0.4,
            "THINK_BATCH_SIZE": 4,
            "THINK_CONTINUATION_SUFFIX": "\n\nWait, I have enough analysis. Let me write the final solution now.\n</think>\n\n```python\n",
            "THINK_CONTINUATION_MAX_NEW_TOKENS": 512,
            "THINK_CONTINUATION_TEMPERATURE": 0.2,
            "TARGET_TRAIN_EXAMPLES": 70,
            "REPAIR_TEMPLATE": "{prompt}|{bad_code}|{error}",
            "make_solve_prompt": lambda t: t["prompt"],
            "_chat_template": lambda p, enable_thinking=False: f"<chat think={enable_thinking}>{p}",
            "generate_prompts_sharded": fake_shard,
            "extract_python_code": fake_extract,
            "verify_evalplus": fake_verify,
        },
    )
    examples, stats, gpu_mins, info = ns["mine_asymmetric_frontier"](object(), tasks, k_rollouts=2)

    assert gpu_mins >= 0.0 and info["n_tasks"] == 2 and info["fast_solved"] == 0 and info["n_models"] == 1
    # Early-stop drops task 1 after its rollout-1 win, so rollout 2 samples only
    # task 2 (truncated). Its continuation code is invalid, so Stage C repairs
    # task 2 from its rollout-1 loss.
    assert stats == {
        "fast_solved": 0,
        "frontier": 1,
        "unsolved": 1,
        "repaired": 1,
        "repair_attempts": 1,
        "stage_b_rollouts": 3,
        "truncated_think": 1,
        "think_rescue_attempts": 1,
        "think_rescue_codes": 1,
        "think_rescue_wins": 0,
        "stage_c_rollouts": 1,
        "stage_c_truncated": 0,
    }
    assert [(e["source"], e["prompt"]) for e in examples] == [
        ("think_amortized", "problem 1"),
        ("repair_amortized", "problem 2"),
    ]
    assert examples[0]["weight"] == pytest.approx(1.0)
    assert examples[1]["weight"] == pytest.approx(1.5)
    assert "good_solution" in examples[0]["completion"]
    assert "good_repair" in examples[1]["completion"]
    assert calls.get("stage_c") == 1
    assert info["fast_replay_examples"] == []


def test_mine_captures_on_policy_greedy_replay_from_stage_a():
    _, tree = _source_tree()
    tasks = [
        {"task_id": "Mbpp/10", "prompt": "problem 10", "entry_point": "f"},
        {"task_id": "Mbpp/11", "prompt": "problem 11", "entry_point": "g"},
    ]

    def fake_extract(text, require_end_think=False):
        if "</think>" in text:
            text = text.split("</think>")[-1]
        elif require_end_think:
            return ""
        if "```python" in text:
            return text.split("```python")[-1].split("```")[0].strip()
        return text.strip()

    def fake_verify(code, task):
        ok = "good" in code
        return ok, "" if ok else "AssertionError: mismatch"

    def fake_shard(models, prompts, batch_size, max_new_tokens, temperature, enable_thinking=False, raw_prompts=False):
        if enable_thinking:
            return ["thinking </think>```python\ngood_thinking\n```"] * len(prompts)
        out = []
        for p in prompts:
            out.append("```python\ngood_greedy\n```" if "problem 10" in p else "bad_greedy")
        return out

    ns = _exec_nodes(
        [_function_node(tree, "mine_asymmetric_frontier")],
        {
            "time": __import__("time"),
            "MAX_NEW_TOKENS_SOLVE": 512,
            "MAX_NEW_TOKENS_THINK": 2048,
            "MAX_NEW_TOKENS_REPAIR": 768,
            "TEMPERATURE_SOLVE": 0.7,
            "TEMPERATURE_REPAIR": 0.4,
            "THINK_BATCH_SIZE": 4,
            "THINK_CONTINUATION_SUFFIX": "\n\nWait, I have enough analysis.\n</think>\n\n```python\n",
            "THINK_CONTINUATION_MAX_NEW_TOKENS": 512,
            "THINK_CONTINUATION_TEMPERATURE": 0.2,
            "TARGET_TRAIN_EXAMPLES": 70,
            "REPAIR_TEMPLATE": "{prompt}|{bad_code}|{error}",
            "make_solve_prompt": lambda t: t["prompt"],
            "_chat_template": lambda p, enable_thinking=False: f"<chat think={enable_thinking}>{p}",
            "generate_prompts_sharded": fake_shard,
            "extract_python_code": fake_extract,
            "verify_evalplus": fake_verify,
        },
    )
    examples, stats, _, info = ns["mine_asymmetric_frontier"]([object()], tasks, k_rollouts=1)

    assert stats["fast_solved"] == 1 and stats["frontier"] == 1
    replay = info["fast_replay_examples"]
    assert len(replay) == 1
    assert replay[0]["source"] == "on_policy_fast_replay"
    assert replay[0]["task_id"] == "Mbpp/10"
    assert replay[0]["prompt"] == "problem 10"
    assert replay[0]["weight"] == pytest.approx(0.8)
    assert "good_greedy" in replay[0]["completion"]
    # The fast-solved task is never sent to Stage B (only task 11 is mined).
    assert [e["source"] for e in examples] == ["think_amortized"]
    assert examples[0]["prompt"] == "problem 11"


def test_lora_base_drift_sums_squared_norms_of_ba():
    _, tree = _source_tree()
    torch = pytest.importorskip("torch")
    ns = _exec_nodes([_function_node(tree, "lora_base_drift")], {"torch": torch, "DEVICE": "cpu"})
    drift = ns["lora_base_drift"]

    def param(values, requires_grad=True):
        return torch.nn.Parameter(torch.tensor(values, dtype=torch.float32), requires_grad=requires_grad)

    # r=2, d_in=4, d_out=3 (non-square, non-identity so the trace identity is exercised).
    a_vals = [[1.0, 2.0, 0.0, -1.0], [0.0, 1.0, -1.0, 0.5]]
    b_vals = [[2.0, -1.0], [0.0, 3.0], [1.0, 1.0]]
    a_vals2 = [[1.0, 1.0, 0.0, 2.0], [1.0, 0.0, 0.0, 0.0]]
    b_vals2 = [[1.0, 2.0], [0.0, -1.0], [2.0, 0.0]]
    expected = float(
        torch.sum((torch.tensor(b_vals) @ torch.tensor(a_vals)) ** 2)
        + torch.sum((torch.tensor(b_vals2) @ torch.tensor(a_vals2)) ** 2)
    )
    params = [
        ("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight", param(a_vals)),
        ("base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight", param(b_vals)),
        ("base_model.model.layers.1.mlp.down_proj.lora_A.default.weight", param(a_vals2)),
        ("base_model.model.layers.1.mlp.down_proj.lora_B.default.weight", param(b_vals2)),
        ("base_model.model.layers.0.self_attn.k_proj.lora_A.default.weight", param([[1.0, 1.0]], requires_grad=False)),
        ("base_model.model.layers.0.self_attn.k_proj.lora_B.default.weight", param([[5.0]], requires_grad=False)),
    ]
    model = SimpleNamespace(named_parameters=lambda: list(params))
    value = drift(model)
    assert value.item() == pytest.approx(expected)
    # The penalty is differentiable and its gradient matches the materialized form.
    value.backward()
    got_grad = params[0][1].grad.clone()
    a_t = torch.tensor(a_vals, requires_grad=True)
    torch.sum((torch.tensor(b_vals) @ a_t) ** 2).backward()
    assert torch.allclose(got_grad, a_t.grad, atol=1e-5)
    empty = SimpleNamespace(named_parameters=lambda: [])
    assert drift(empty).item() == 0.0


def test_epoch_selection_score_penalizes_retention_drop():
    _, tree = _source_tree()
    ns = _exec_nodes([_function_node(tree, "_epoch_selection_score")], {})
    score = ns["_epoch_selection_score"]
    assert score(0.60) == pytest.approx(0.60)
    assert score(0.60, 0.70, 0.70) == pytest.approx(0.60)
    assert score(0.60, 0.65, 0.70) == pytest.approx(0.55)
    assert score(0.60, 0.75, 0.70) == pytest.approx(0.60)
    # A noisy +0.05 select gain with a -0.10 retention drop loses to parent.
    assert score(0.55, 0.60, 0.70) < 0.50


def test_assemble_training_batch_mixes_on_policy_replay_and_enforces_g4_g5():
    import random

    _, tree = _source_tree()
    ns = _exec_nodes(
        [_function_node(tree, "assemble_training_batch")],
        {
            "SEED": 42,
            "REPLAY_FRACTION": 0.45,
            "ON_POLICY_REPLAY_TARGET": 40,
            "SYNTHETIC_CAP": 0.7,
            "EXTERNAL_MIN": 0.3,
            "math": math,
            "random": random,
        },
    )
    assemble = ns["assemble_training_batch"]
    synth = [
        {"prompt": f"s{i}", "completion": f"```python\ns{i}\n```", "weight": 1.0, "source": "think_amortized"}
        for i in range(70)
    ]
    ext = [
        {"prompt": f"e{i}", "completion": f"```python\ne{i}\n```", "weight": 0.8, "source": "external_anchor_replay"}
        for i in range(200)
    ]
    onp = [
        {"prompt": f"p{i}", "completion": f"```python\np{i}\n```", "weight": 0.8, "source": "on_policy_fast_replay"}
        for i in range(129)
    ]
    train_set, mix = assemble(synth, ext, onp, gen=1)
    assert mix["n_synth"] == 70
    assert mix["n_on_policy_replay"] == 40
    assert mix["n_external_replay"] == math.ceil(70 * 0.45)
    assert mix["n_replay"] == mix["n_external_replay"] + 40
    assert mix["synthetic_ratio"] <= 0.7 and mix["external_ratio"] >= 0.3
    assert mix["human_external_ratio"] >= 0.2
    assert len(train_set) == 70 + mix["n_replay"]
    assert sum(1 for e in train_set if e["source"] == "on_policy_fast_replay") == 40
    train_set2, _ = assemble(synth, ext, onp, gen=1)
    assert [e["completion"] for e in train_set] == [e["completion"] for e in train_set2]
    # Empty on-policy pool falls back to canonical external replay and still passes G4/G5.
    _, mix3 = assemble(synth, ext, [], gen=1)
    assert mix3["n_on_policy_replay"] == 0 and mix3["external_ratio"] >= 0.3
    # On-policy replay counts toward the G5 replay share; human-canonical share
    # is reported separately and can be zero when only on-policy replay exists.
    _, mix4 = assemble(synth, [], onp, gen=1)
    assert mix4["n_external_replay"] == 0 and mix4["external_ratio"] >= 0.3
    assert mix4["human_external_ratio"] == 0.0
    # An entirely empty replay pool cannot satisfy G5 (synthetic-only fails G4).
    with pytest.raises(RuntimeError, match="G4/G5"):
        assemble(synth, [], [], gen=1)


def test_mine_cache_roundtrip_and_validation(tmp_path):
    import os

    _, tree = _source_tree()
    ns = _exec_nodes(
        [
            _function_node(tree, "_json_pack"),
            _function_node(tree, "json_object_hook"),
            _function_node(tree, "save_mine_cache"),
            _function_node(tree, "load_mine_cache"),
        ],
        {"json": json, "os": os},
    )
    synth = [{"prompt": "p", "completion": "c", "weight": 1.0, "source": "think_amortized"}]
    replay = [
        {"prompt": "q", "completion": "d", "weight": 0.8, "source": "on_policy_fast_replay", "task_id": "Mbpp/1"}
    ]
    stats = {"fast_solved": 1, "frontier": 1}
    path = ns["save_mine_cache"](
        str(tmp_path / "cache"), 1, synth, replay, stats, 12.5, {"n_models": 2}, 4, "sha"
    )
    loaded = ns["load_mine_cache"]([str(tmp_path / "cache")], 1, 4, "sha")
    assert loaded is not None
    assert loaded["synth_examples"] == synth
    assert loaded["fast_replay_examples"] == replay
    assert loaded["stats"] == stats
    assert loaded["mine_mins"] == 0.0
    assert loaded["mining_info"] == {"n_models": 2}
    assert loaded["source_path"] == path
    # Mismatched k or manifest is rejected.
    assert ns["load_mine_cache"]([str(tmp_path / "cache")], 1, 8, "sha") is None
    assert ns["load_mine_cache"]([str(tmp_path / "cache")], 1, 4, "other") is None
    assert ns["load_mine_cache"]([str(tmp_path / "missing")], 1, 4, "sha") is None


def test_think_truncation_rescue_uses_budget_forcing_continuation():
    _, tree = _source_tree()
    suffix = _assignment_value(tree, "THINK_CONTINUATION_SUFFIX")
    max_new = _assignment_value(tree, "THINK_CONTINUATION_MAX_NEW_TOKENS")
    temp = _assignment_value(tree, "THINK_CONTINUATION_TEMPERATURE")
    assert suffix.startswith("\n\nWait, I have enough analysis.")
    assert "</think>" in suffix and suffix.rstrip().endswith("```python")
    assert max_new == 512 and temp == pytest.approx(0.2)

    task = {"task_id": "Mbpp/9", "prompt": "problem 9", "entry_point": "f"}
    calls = {"raw": []}

    def fake_extract(text, require_end_think=False):
        if "</think>" in text:
            text = text.split("</think>")[-1]
        elif require_end_think:
            return ""
        if "```python" in text:
            return text.split("```python")[-1].split("```")[0].strip()
        return text.strip()

    def fake_verify(code, task):
        ok = "good" in code
        return ok, "" if ok else "AssertionError: mismatch"

    def fake_shard(models, prompts, batch_size, max_new_tokens, temperature, enable_thinking=False, raw_prompts=False):
        if not raw_prompts:
            if not enable_thinking:
                return ["bad_stage_a"]
            return ["unfinished reasoning without a closing tag"] * len(prompts)
        calls["raw"].append({
            "prompts": list(prompts), "batch_size": batch_size,
            "max_new_tokens": max_new_tokens, "temperature": temperature,
            "enable_thinking": enable_thinking,
        })
        # Match the real suffix: because the prompt already ends with an opening
        # ```python fence, the model emits only the body plus a closing fence.
        # Extraction must run on raw + suffix + continuation, not continuation alone.
        return ["def good_rescued():\n    return True\n```"] * len(prompts)

    ns = _exec_nodes(
        [_function_node(tree, "mine_asymmetric_frontier")],
        {
            "time": __import__("time"),
            "MAX_NEW_TOKENS_SOLVE": 512,
            "MAX_NEW_TOKENS_THINK": 2048,
            "MAX_NEW_TOKENS_REPAIR": 768,
            "TEMPERATURE_SOLVE": 0.7,
            "TEMPERATURE_REPAIR": 0.4,
            "THINK_BATCH_SIZE": 4,
            "THINK_CONTINUATION_SUFFIX": suffix,
            "THINK_CONTINUATION_MAX_NEW_TOKENS": max_new,
            "THINK_CONTINUATION_TEMPERATURE": temp,
            "TARGET_TRAIN_EXAMPLES": 70,
            "REPAIR_TEMPLATE": "{prompt}|{bad_code}|{error}",
            "make_solve_prompt": lambda t: t["prompt"],
            "_chat_template": lambda p, enable_thinking=False: f"<chat think={enable_thinking}>{p}",
            "generate_prompts_sharded": fake_shard,
            "extract_python_code": fake_extract,
            "verify_evalplus": fake_verify,
        },
    )
    examples, stats, _, info = ns["mine_asymmetric_frontier"]([object()], [task], k_rollouts=1)

    assert len(calls["raw"]) == 1
    req = calls["raw"][0]
    assert req["max_new_tokens"] == 512 and req["temperature"] == pytest.approx(0.2)
    assert req["enable_thinking"] is True
    assert req["prompts"] == [
        "<chat think=True>problem 9" + "unfinished reasoning without a closing tag" + suffix
    ]
    assert stats == {
        "fast_solved": 0,
        "frontier": 1,
        "unsolved": 0,
        "repaired": 0,
        "repair_attempts": 0,
        "stage_b_rollouts": 1,
        "truncated_think": 1,
        "think_rescue_attempts": 1,
        "think_rescue_codes": 1,
        "think_rescue_wins": 1,
        "stage_c_rollouts": 0,
        "stage_c_truncated": 0,
    }
    assert len(examples) == 1 and examples[0]["source"] == "think_amortized"
    assert examples[0]["completion"] == "```python\ndef good_rescued():\n    return True\n```"
    assert info["n_models"] == 1


def test_extract_python_code_accepts_rescued_continuation_after_suffix():
    _, tree = _source_tree()
    suffix = _assignment_value(tree, "THINK_CONTINUATION_SUFFIX")
    ns = _exec_nodes([_function_node(tree, "extract_python_code")], {})
    extract = ns["extract_python_code"]
    assert extract("still thinking without a close", require_end_think=True) == ""
    merged = "still thinking without a close" + suffix + "def add(a, b):\n    return a + b\n```"
    code = extract(merged, require_end_think=True)
    assert code.startswith("def add(a, b):") and "return a + b" in code


def test_generate_prompts_sharded_raw_continuation_bypasses_chat_template():
    _, tree = _source_tree()
    nodes = [
        _function_node(tree, "_model_device"),
        _function_node(tree, "_generate_one_model"),
        _function_node(tree, "_generate_one_model_inner"),
        _function_node(tree, "generate_prompts_sharded"),
    ]
    fake_torch = SimpleNamespace(
        device=lambda value: SimpleNamespace(type="cpu", value=value),
        cuda=SimpleNamespace(is_available=lambda: False),
    )

    def forbidden_generate_batch(*args, **kwargs):
        raise AssertionError("raw continuation must not call chat-templated generate_batch")

    seen = []

    def fake_continuation(model, prompts, max_new_tokens, temperature):
        seen.append((model.name, list(prompts), max_new_tokens, temperature))
        return [f"{model.name}:{p}" for p in prompts], len(prompts)

    ns = _exec_nodes(
        nodes,
        {
            "torch": fake_torch,
            "DEVICE": "cuda:0",
            "ThreadPoolExecutor": __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor,
            "generate_batch": forbidden_generate_batch,
            "generate_continuation_batch": fake_continuation,
        },
    )
    shard = ns["generate_prompts_sharded"]
    models = [SimpleNamespace(name="m0", device="cpu"), SimpleNamespace(name="m1", device="cpu")]
    out = shard(
        models, ["raw0", "raw1", "raw2"], batch_size=2, max_new_tokens=512,
        temperature=0.2, enable_thinking=True, raw_prompts=True,
    )
    assert out == ["m0:raw0", "m0:raw1", "m1:raw2"]
    assert sorted(seen) == [
        ("m0", ["raw0", "raw1"], 512, 0.2),
        ("m1", ["raw2"], 512, 0.2),
    ]
    source = SRC.read_text(encoding="utf-8")
    assert "max_length=None" in source
    assert "raw_prompts=True" in source
