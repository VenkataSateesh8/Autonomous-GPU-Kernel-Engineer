import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from agent import templates as T
from agent.decision import classify
from agent.engine import RunConfig, run_agent
from agent.generators import LLMGenerator, OfflineGenerator, build_pool, parse_llm_response
from agent.ops import OPS, compare, make_cases
from agent.sandbox import run_worker
from agent.store import Store

SIZES = {"elementwise": 20000, "reduce": 50000, "rows": 64, "matmul": 48}


def ev(key, cand, inc=None, backend="cpu", size=None):
    return run_worker({"mode": "eval", "op": key, "backend": backend, "size": size or SIZES[OPS[key].kind], "seed": 0,
                       "repeats": 3, "budget_s": 1, "candidate": cand, "incumbent": inc}, 60)


def test_threshold_rule():
    base = {"compiled": True, "correct": True, "incumbent_ms": 1.0}
    assert classify({**base, "runtime_ms": 0.99}, 1.0)["reason"] == "accepted"        # exactly 1% faster
    assert classify({**base, "runtime_ms": 0.995}, 1.0)["reason"] == "below_threshold"
    assert classify({**base, "runtime_ms": 1.2}, 1.0)["reason"] == "slower"
    assert classify({**base, "runtime_ms": 0.1, "correct": False}, 1.0)["reason"] == "incorrect"
    assert classify({"compiled": False}, 1.0)["reason"] == "compile_error"
    assert classify({"timeout": True}, 1.0)["reason"] == "timeout"
    assert classify({**base, "runtime_ms": 0.5}, 1.0, is_baseline=True)["reason"] == "baseline"


@pytest.mark.parametrize("key", list(OPS))
def test_cpu_baseline_correct_and_wrong_variants_rejected(key):
    op = OPS[key]
    assert ev(key, T.cpu_baseline(op))["correct"], key
    for p in build_pool(op, "cpu"):
        r = ev(key, p)
        should_fail = any(w in p["strategy"] for w in ("float16", "approximation", "mean instead", "sample half",
                                                       "skip max", "transposed"))
        assert r["correct"] != should_fail, (key, p["strategy"], r.get("error"))


def test_compile_error_and_timeout_and_input_mutation():
    c = dict(block=1, ept=1)
    assert "SyntaxError" in ev("relu", dict(code="def kernel(a:\n", **c))["compile_error"]
    assert "kernel" in ev("relu", dict(code="x = 1\n", **c))["compile_error"]
    r = run_worker({"mode": "eval", "op": "relu", "backend": "cpu", "size": 100, "candidate":
                    dict(code="def kernel(a):\n    while True: pass\n", **c), "repeats": 1}, timeout=3)
    assert r["timeout"]
    r = ev("relu", dict(code="def kernel(a):\n    a[:] = np.maximum(a, 0)\n    return a\n", **c))
    assert not r["correct"] and "modified" in r["error"]


def test_paired_benchmark_reports_incumbent():
    base = T.cpu_baseline(OPS["relu"])
    r = ev("relu", base, inc=base, size=200000)
    assert r["correct"] and r["incumbent_ms"] > 0 and abs(r["runtime_ms"] / r["incumbent_ms"] - 1) < 0.6


def test_engine_end_to_end_and_registry(tmp_path):
    store = Store(tmp_path)
    cfg = RunConfig("matmul", 4, 128, "cpu", repeats=5, budget_s=1)
    events = list(run_agent(cfg, OfflineGenerator(OPS["matmul"], "cpu", 1), store))
    run = events[-1]["run"]
    assert events[-1]["type"] == "done" and len(run["attempts"]) == 5
    # every accepted kernel was correct and beat the incumbent by >= 1%
    for a in run["attempts"][1:]:
        if a["accepted"]:
            assert a["correct"] and a["speedup_pct"] >= 1.0
    best = next(a for a in run["attempts"] if a["id"] == run["best_id"])
    assert best["correct"]
    assert store.best("matmul", "cpu")["code"] == best["code"]
    assert store.list_runs()[0]["run_id"] == run["run_id"]
    # second run re-benchmarks the registry best
    run2 = list(run_agent(cfg, OfflineGenerator(OPS["matmul"], "cpu", 2), store))[-1]["run"]
    assert any(a["id"] == "registry" for a in run2["attempts"])


def test_offline_generator_exhausts():
    g = OfflineGenerator(OPS["softmax"], "cpu", 0)
    seen = []
    while (c := g.propose([], None)) is not None:
        seen.append(c)
    assert len(seen) == len(build_pool(OPS["softmax"], "cpu")) - 0 or len(seen) >= 4


def test_llm_parsing_and_generation_with_fake_client():
    text = ("STRATEGY: warp shuffle\nHYPOTHESIS: fewer syncs\nBLOCK: 512\nEPT: 8\n```cuda\n__global__ void k(){}\n```")
    d = parse_llm_response(text)
    assert (d["strategy"], d["block"], d["ept"]) == ("warp shuffle", 512, 8) and "__global__" in d["code"]
    with pytest.raises(ValueError):
        parse_llm_response("no code here")

    seen = {}

    class Fake:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                seen.update(kw)
                body = "STRATEGY: s\nHYPOTHESIS: h\nBLOCK: 1\nEPT: 1\n```python\ndef kernel(a):\n    return np.maximum(a, 0)\n```"
                return SimpleNamespace(content=[SimpleNamespace(text=body)], usage=SimpleNamespace(input_tokens=10, output_tokens=5))

    gen = LLMGenerator(OPS["relu"], "cpu", "k", "claude-x", provider="anthropic", client=Fake)
    base = dict(T.cpu_baseline(OPS["relu"]), id="baseline", strategy="b", runtime_ms=1.0, reason="baseline")
    cand = gen.propose([base], base)
    assert cand["tokens"] == 15 and cand["source"] == "llm"
    assert "relu" in seen["system"].lower() or "ReLU" in seen["system"]
    cfg = RunConfig("relu", 1, 50000, "cpu", repeats=5, budget_s=1)
    run = list(run_agent(cfg, gen, None))[-1]["run"]
    assert run["attempts"][1]["source"] == "llm" and run["attempts"][1]["correct"]


def test_generation_failure_is_recorded_not_fatal():
    class Boom:
        def propose(self, *a):
            raise RuntimeError("api down")
    run = list(run_agent(RunConfig("relu", 2, 5000, "cpu", repeats=3, budget_s=1), Boom(), None))[-1]["run"]
    assert [a["reason"] for a in run["attempts"][1:]] == ["generation_error"] * 2
    assert run["best_id"] == "baseline"


def test_reference_data_shapes():
    for op in OPS.values():
        cases = make_cases(op, SIZES[op.kind])
        assert len(cases) >= 3
        ins = cases[-1]["inputs"]
        ref = op.ref(*ins)
        assert compare(op, ref.astype(np.float32), ref)[0]
