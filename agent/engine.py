"""The autonomous agent loop.

    baseline -> [registry best] -> for each of N kernels: generate -> compile -> validate -> benchmark vs
    current best -> accept iff correct AND >= threshold faster -> final head-to-head vs baseline -> registry
"""
from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import asdict, dataclass
from typing import Iterator

from . import templates as T
from . import triton_templates as TT
from .decision import classify
from .ops import OPS, case_labels, throughput
from .sandbox import run_worker


@dataclass
class RunConfig:
    op_key: str
    n_kernels: int
    size: int
    backend: str = "cpu"
    repeats: int = 30
    budget_s: float = 5.0
    threshold_pct: float = 1.0
    seed: int = 0
    timeout_s: float = 180.0
    use_registry: bool = True
    generator: str = ""
    patience: int = 0          # stop after this many consecutive kernels without an accepted improvement (0 = off)
    time_torch: bool = True    # also time the PyTorch implementation to report speedup vs the reference


def _task(cfg: RunConfig, cand: dict, inc: dict | None, time_torch: bool = False) -> dict:
    keep = lambda c: {"code": c["code"], "block": c["block"], "ept": c["ept"], "warps": c.get("warps")}  # noqa: E731
    return {"mode": "eval", "op": cfg.op_key, "backend": cfg.backend, "size": cfg.size, "seed": cfg.seed,
            "repeats": cfg.repeats, "budget_s": cfg.budget_s, "candidate": keep(cand),
            "incumbent": keep(inc) if inc else None, "time_torch": bool(cfg.time_torch and time_torch)}


def _evaluate(cfg: RunConfig, cand: dict, inc: dict | None, aid: str, is_baseline=False) -> dict:
    res = run_worker(_task(cfg, cand, inc, time_torch=is_baseline), cfg.timeout_s)
    d = classify(res, cfg.threshold_pct, is_baseline)
    return {
        "id": aid, "source": cand.get("source", "offline"), "strategy": cand.get("strategy", ""),
        "hypothesis": cand.get("hypothesis", ""), "block": cand.get("block"), "ept": cand.get("ept"), "warps": cand.get("warps"),
        "torch_ms": res.get("torch_ms"), "reference": res.get("reference"),
        "code": cand.get("code", ""), "tokens": cand.get("tokens", 0),
        "compiled": bool(res.get("compiled")), "correct": bool(res.get("correct")),
        "compile_error": res.get("compile_error"), "error": res.get("error") or res.get("fatal"),
        "max_abs_err": res.get("max_abs_err"), "cases": res.get("cases", []),
        "runtime_ms": res.get("runtime_ms"), "std_ms": res.get("std_ms"), "runs": res.get("runs"),
        "incumbent_ms": res.get("incumbent_ms"), "device": res.get("device"),
        "incumbent_id": inc["id"] if inc else None, **d,
    }


def run_agent(cfg: RunConfig, generator, store=None) -> Iterator[dict]:
    op = OPS[cfg.op_key]
    run = {"run_id": dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4],
           "created": dt.datetime.now().isoformat(timespec="seconds"), "config": asdict(cfg),
           "attempts": [], "best_id": None, "final_check": None, "summary": None, "notes": [], "device": None}
    attempts = run["attempts"]
    yield {"type": "start", "run": run, "cases": case_labels(op, cfg.size)}

    # ---- 1. baseline ----
    base_fn = {"cuda": T.cuda_baseline, "triton": TT.baseline}.get(cfg.backend, T.cpu_baseline)
    base_c = dict(base_fn(op),
                  strategy="baseline (straightforward implementation)", source="baseline",
                  hypothesis="Reference implementation; defines the starting point.")
    yield {"type": "generating", "label": "Benchmarking the baseline kernel", "run": run}
    base = _evaluate(cfg, base_c, None, "baseline", True)
    attempts.append(base)
    run["device"] = base.get("device")
    yield {"type": "evaluated", "attempt": base, "run": run}
    if not base["accepted"]:
        run["notes"].append(f"Baseline failed ({base['reason']}): {base['explanation']}")
        yield {"type": "abort", "run": run}
        return
    incumbent = base
    start_best = base
    if hasattr(generator, "set_context"):
        generator.set_context({"size": cfg.size, "torch_ms": base.get("torch_ms"), "device": run["device"]})

    # ---- 2. previous registry best (same op + backend) ----
    prev = store.best(cfg.op_key, cfg.backend) if (store and cfg.use_registry) else None
    if prev:
        yield {"type": "generating", "label": f"Re-benchmarking registry best v{prev['version']} against the baseline", "run": run}
        rc = dict(code=prev["code"], block=prev["block"], ept=prev["ept"], warps=prev.get("warps"), strategy=f"registry v{prev['version']}: {prev['strategy']}",
                  source="registry", hypothesis="Best kernel from an earlier run.")
        ra = _evaluate(cfg, rc, base, "registry")
        attempts.append(ra)
        yield {"type": "evaluated", "attempt": ra, "run": run}
        if ra["accepted"]:
            incumbent = start_best = ra

    # ---- 3. generate N kernels ----
    since_gain = 0
    for i in range(1, cfg.n_kernels + 1):
        if cfg.patience and since_gain >= cfg.patience:
            run["notes"].append(f"Stopping condition: {cfg.patience} kernels in a row without an accepted improvement.")
            break
        yield {"type": "generating", "label": f"Agent is writing kernel {i}/{cfg.n_kernels}…", "run": run}
        aid = f"k{i:02d}"
        try:
            cand = generator.propose(attempts, incumbent)
        except Exception as e:  # noqa: BLE001
            a = {"id": aid, "source": "llm", "strategy": "(generation failed)", "hypothesis": "", "block": None, "ept": None,
                 "code": "", "compiled": False, "correct": False, "reason": "generation_error", "accepted": False,
                 "speedup_pct": None, "explanation": f"{type(e).__name__}: {e}"[:300], "error": f"{type(e).__name__}: {e}"[:300],
                 "runtime_ms": None, "cases": []}
            attempts.append(a)
            yield {"type": "evaluated", "attempt": a, "run": run}
            continue
        if cand is None:
            run["notes"].append(f"The offline library ran out of new strategies after {i - 1} kernels.")
            yield {"type": "exhausted", "run": run}
            break
        yield {"type": "generated", "candidate": dict(cand, id=aid), "run": run}
        a = _evaluate(cfg, cand, incumbent, aid)
        attempts.append(a)
        if a["accepted"]:
            incumbent, since_gain = a, 0
        else:
            since_gain += 1
        yield {"type": "evaluated", "attempt": a, "run": run}

    # ---- 4. final head-to-head, summary, registry ----
    best = incumbent
    run["best_id"] = best["id"]
    summary = {"baseline_ms": base["runtime_ms"], "best_ms": best["runtime_ms"], "speedup_x": 1.0,
               "n_correct": sum(a["correct"] for a in attempts if a["id"] not in ("baseline", "registry")),
               "n_accepted": sum(a["reason"] == "accepted" and a["source"] != "registry" for a in attempts),
               "n_generated": sum(a["id"].startswith("k") for a in attempts),
               "n_compiled": sum(bool(a.get("compiled")) for a in attempts if a["id"].startswith("k")),
               "torch_ms": base.get("torch_ms"), "reference": base.get("reference")}
    if best["id"] != "baseline":
        yield {"type": "generating", "label": "Final head-to-head: best kernel vs baseline", "run": run}
        res = run_worker(_task(cfg, best, base), cfg.timeout_s)
        if res.get("correct") and res.get("runtime_ms") and res.get("incumbent_ms"):
            fc = {"best_ms": res["runtime_ms"], "baseline_ms": res["incumbent_ms"],
                  "speedup_x": res["incumbent_ms"] / res["runtime_ms"]}
            run["final_check"] = fc
            summary.update(best_ms=fc["best_ms"], baseline_ms=fc["baseline_ms"], speedup_x=fc["speedup_x"])
            if res.get("torch_ms"):
                summary["torch_ms"] = res["torch_ms"]
        else:
            run["notes"].append("Final head-to-head benchmark failed; using the per-attempt measurements.")
            summary["speedup_x"] = base["runtime_ms"] / best["runtime_ms"]
    n_gen = max(summary["n_generated"], 1)
    summary.update(compile_rate_pct=100.0 * summary["n_compiled"] / n_gen, correct_rate_pct=100.0 * summary["n_correct"] / n_gen,
                   speedup_vs_torch_x=(summary["torch_ms"] / summary["best_ms"]) if summary.get("torch_ms") and summary.get("best_ms") else None,
                   best_throughput=throughput(op, cfg.size, summary["best_ms"]))
    run["summary"] = summary

    if store:
        improved = best["source"] != "registry" and best["id"] != "baseline"
        if improved or (best["id"] == "baseline" and not prev):
            ver = store.add_version(cfg.op_key, cfg.backend, run["device"], {
                "timestamp": run["created"], "run_id": run["run_id"], "runtime_ms": summary["best_ms"],
                "baseline_ms": summary["baseline_ms"], "speedup_x": summary["speedup_x"], "size": cfg.size,
                "strategy": best["strategy"], "block": best["block"], "ept": best["ept"], "warps": best.get("warps"),
                "speedup_vs_torch_x": summary["speedup_vs_torch_x"], "code": best["code"]})
            run["notes"].append(f"Registry updated: {cfg.op_key} ({cfg.backend}) is now v{ver}.")
        else:
            run["notes"].append("Registry unchanged: nothing beat the existing best kernel.")
        store.save_run(run)
    yield {"type": "done", "run": run}
