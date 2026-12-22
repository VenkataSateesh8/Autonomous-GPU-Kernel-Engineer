"""Isolated evaluation worker.

Each candidate is compiled, validated and benchmarked in its own subprocess so that a crashing
kernel (illegal memory access, infinite loop, bad NumPy code) can never take the app down.

The candidate and the current best are timed *interleaved in the same process*, so GPU clocks,
thermals and background load affect both equally.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
import traceback

import numpy as np

MARK = "@@RESULT@@"


def _trim(s: str, n: int = 1500) -> str:
    return s if len(s) <= n else s[:n] + " …"


def probe() -> dict:
    out = {"cupy": False, "cuda": False, "device": None, "error": None, "torch": None, "torch_cuda": False, "triton": None,
           "torch_device": None}
    try:
        import torch
        out["torch"], out["torch_cuda"] = torch.__version__, bool(torch.cuda.is_available())
        if out["torch_cuda"]:
            out["torch_device"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import cupy as cp
        out["cupy"] = True
        if cp.cuda.runtime.getDeviceCount() > 0:
            from .backends import CudaBackend
            out["cuda"], out["device"] = True, CudaBackend().device
    except Exception as e:  # noqa: BLE001
        out["error"] = _trim(f"{type(e).__name__}: {e}", 300)
    return out


def evaluate(task: dict) -> dict:
    from .backends import get_backend, make_torch_timer
    from .ops import OPS, compare, make_cases, reference, reference_name

    op, be = OPS[task["op"]], get_backend(task["backend"])
    cand, inc = task["candidate"], task.get("incumbent")
    res = {"compiled": False, "correct": False, "device": be.device, "reference": reference_name()}

    try:
        fn = be.compile(op, cand)
    except Exception as e:  # noqa: BLE001
        res["compile_error"] = _trim(f"{type(e).__name__}: {e}")
        return res
    res["compiled"] = True

    # ---- correctness on several shapes + a stress case, against a float64 reference ----
    cases = make_cases(op, task["size"], task.get("seed", 0))
    report, worst = [], 0.0
    for c in cases:
        try:
            ctx = be.prepare(op, c["inputs"])
            out = be.run(fn, op, cand, ctx)
            ok, err, note = compare(op, out, reference(op, c["inputs"]))
        except Exception as e:  # noqa: BLE001
            report.append({"case": c["name"], "ok": False, "max_abs_err": None, "note": _trim(f"{type(e).__name__}: {e}", 300)})
            res["error"] = f"{c['name']}: {report[-1]['note']}"
            break
        report.append({"case": c["name"], "ok": ok, "max_abs_err": err, "note": note})
        worst = max(worst, err if np.isfinite(err) else 1e30)
        if not ok:
            res["error"] = f"{c['name']}: {note}"
            break
    res["cases"] = report
    res["max_abs_err"] = worst
    res["correct"] = len(report) == len(cases) and all(r["ok"] for r in report)
    if not res["correct"]:
        return res

    # ---- paired benchmark on the main case ----
    ctx = be.prepare(op, cases[-1]["inputs"])
    fn_inc = None
    if inc:
        try:
            fn_inc = be.compile(op, inc)
        except Exception as e:  # noqa: BLE001
            res["incumbent_error"] = _trim(f"{type(e).__name__}: {e}")
    ft = make_torch_timer(op, cases[-1]["inputs"], task["backend"] in ("cuda", "triton")) if task.get("time_torch") else None
    warm = 3 if task["backend"] in ("cuda", "triton") else 1
    for _ in range(warm):
        be.time_once(fn, op, cand, ctx)
        if fn_inc:
            be.time_once(fn_inc, op, inc, ctx)
        if ft:
            ft()
    tc, ti, tt = [], [], []
    t0 = time.perf_counter()
    for r in range(int(task.get("repeats", 30))):
        order = ["c", "i", "t"]
        k = r % 3
        order = order[k:] + order[:k]  # rotate so no timer is always first
        for who in order:
            if who == "c":
                tc.append(be.time_once(fn, op, cand, ctx))
            elif who == "i" and fn_inc:
                ti.append(be.time_once(fn_inc, op, inc, ctx))
            elif who == "t" and ft:
                tt.append(ft())
        if time.perf_counter() - t0 > task.get("budget_s", 5.0) and len(tc) >= 5:
            break
    if tt:
        res["torch_ms"] = statistics.median(tt)
    res.update(runtime_ms=statistics.median(tc), std_ms=statistics.pstdev(tc), runs=len(tc))
    if ti:
        res.update(incumbent_ms=statistics.median(ti), incumbent_std_ms=statistics.pstdev(ti))
    return res


def main() -> None:
    task = json.loads(sys.stdin.read())
    try:
        res = probe() if task.get("mode") == "probe" else evaluate(task)
    except Exception as e:  # noqa: BLE001
        res = {"fatal": _trim(f"{type(e).__name__}: {e}", 400), "trace": traceback.format_exc()[-1200:]}
    sys.stdout.write("\n" + MARK + json.dumps(res, default=float) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
