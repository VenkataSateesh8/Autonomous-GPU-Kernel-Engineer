"""Tests for the requirements added on top of the base agent: PyTorch reference, Triton backend, LLM providers, feedback, stopping."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agent import triton_templates as TT
from agent.engine import RunConfig, run_agent
from agent.generators import PROVIDERS, LLMGenerator, OfflineGenerator, build_pool
from agent.ops import OPS, get_torch, make_cases, reference, throughput
from agent.prompts import system_prompt, user_prompt
from agent.sandbox import run_worker

ROOT = Path(__file__).resolve().parent.parent
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("key", list(OPS))
def test_pytorch_reference_matches_numpy_reference(key):
    op = OPS[key]
    size = {"elementwise": 3000, "reduce": 5000, "rows": 16, "matmul": 32}[op.kind]
    ins = make_cases(op, size)[-1]["inputs"]
    assert np.allclose(reference(op, ins), op.ref(*ins), rtol=1e-9, atol=1e-9)


def test_cpu_run_reports_pytorch_speedup_reliability_and_throughput():
    cfg = RunConfig("relu", 2, 100000, "cpu", repeats=5, budget_s=1)
    s = list(run_agent(cfg, OfflineGenerator(OPS["relu"], "cpu", 0), None))[-1]["run"]["summary"]
    assert s["torch_ms"] > 0 and s["speedup_vs_torch_x"] > 0 and "PyTorch" in s["reference"]
    assert 0 <= s["compile_rate_pct"] <= 100 and s["best_throughput"]["unit"] == "GB/s"


def test_patience_stops_the_loop():
    class Same:  # proposes the baseline again and again: never a gain
        def propose(self, attempts, inc):
            return dict(code=inc["code"], block=1, ept=1, strategy="same", hypothesis="", source="x")
    cfg = RunConfig("relu", 8, 50000, "cpu", repeats=3, budget_s=1, patience=2, time_torch=False)
    run = list(run_agent(cfg, Same(), None))[-1]["run"]
    assert len(run["attempts"]) == 1 + 2 and any("Stopping condition" in n for n in run["notes"])


def test_openai_compatible_provider_and_feedback_prompt():
    seen = {}

    def http(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        body = "STRATEGY: bigger block\nHYPOTHESIS: h\nBLOCK: 512\nEPT: 1\nWARPS: 8\n```python\n" + TT.elementwise(OPS["relu"], "one", 512, 8) + "```"
        return {"choices": [{"message": {"content": body}}], "usage": {"total_tokens": 77}}

    kind, url, model, _ = PROVIDERS["Groq (OpenAI-compatible)"]
    gen = LLMGenerator(OPS["relu"], "triton", "KEY", model, provider=kind, base_url=url, http=http)
    gen.set_context({"size": 1 << 20, "torch_ms": 0.02, "device": "Tesla T4"})
    inc = dict(TT.baseline(OPS["relu"]), id="baseline", strategy="base", runtime_ms=0.055, reason="baseline")
    cand = gen.propose([inc], inc)
    assert seen["url"].endswith("/chat/completions") and seen["headers"]["Authorization"] == "Bearer KEY"
    assert (cand["block"], cand["warps"], cand["tokens"]) == (512, 8, 77)
    user = seen["payload"]["messages"][1]["content"]
    assert "PyTorch reference" in user and "GB/s" in user and "Tesla T4" in user
    assert "@triton.jit" in seen["payload"]["messages"][0]["content"] + user


def test_prompts_cover_every_backend_and_op():
    for op in OPS.values():
        for be in ("cpu", "cuda", "triton"):
            assert op.title in system_prompt(op, be)
    assert "WARPS:" in system_prompt(OPS["matmul"], "triton")


def test_throughput_units():
    assert throughput(OPS["matmul"], 1024, 10.0)["unit"] == "GFLOP/s"
    assert throughput(OPS["relu"], 1 << 20, 0.0) is None


def test_triton_pool_exists_for_every_op():
    for op in OPS.values():
        assert len(build_pool(op, "triton")) >= 6, op.key
        assert TT.baseline(op)["code"]


def test_triton_backend_without_gpu_fails_cleanly():
    if torch.cuda.is_available():
        pytest.skip("GPU present")
    r = run_worker({"mode": "eval", "op": "relu", "backend": "triton", "size": 100, "candidate": TT.baseline(OPS["relu"]), "repeats": 1}, 60)
    assert not r.get("correct") and "CUDA GPU" in (r.get("fatal") or "")


def test_triton_templates_correct_in_interpreter():
    pytest.importorskip("triton")
    p = subprocess.run([sys.executable, "tools/check_triton_templates.py", "--interpret", "--ops", "relu,reduction_sum,softmax,matmul"],
                       cwd=ROOT, capture_output=True, text=True, timeout=280)
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-400:]
