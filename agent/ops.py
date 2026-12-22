"""Catalogue of operations the agent can optimise, with NumPy references and test-data generation."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

try:  # exact erf for GELU
    from scipy.special import erf as _erf
except Exception:  # noqa: BLE001
    _erf = np.vectorize(math.erf, otypes=[np.float64])

COLS = 1024  # row width for softmax


@dataclass(frozen=True)
class Op:
    key: str
    title: str
    kind: str                       # elementwise | reduce | rows | matmul
    n_inputs: int
    description: str
    formula: str
    ref: Callable
    rtol: float
    atol: float
    default_size: dict
    size_label: str
    cuda_expr: str = ""             # elementwise: expression using $a / $b
    cuda_expr_fast: str = ""        # optional faster / approximate variant
    np_expr: str = ""
    py_expr: str = ""
    np_prelude: str = ""
    np_wrong_expr: str = ""         # a plausible-but-wrong NumPy variant (exercises the correctness gate)
    tri_expr: str = ""              # elementwise: Triton expression using $a / $b (already-loaded values)


def _f64(x):
    return x.astype(np.float64)


_ERF_PRELUDE = (
    "try:\n    from scipy.special import erf as _erf\n"
    "except ImportError:\n    _erf = np.vectorize(math.erf, otypes=[np.float32])\n"
)


def _softmax_ref(x):
    x = _f64(x)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


OPS: dict[str, Op] = {}


def _reg(op: Op):
    OPS[op.key] = op


_reg(Op("vector_add", "Vector addition", "elementwise", 2, "Adds two vectors element by element.",
        "out[i] = a[i] + b[i]", lambda a, b: _f64(a) + _f64(b), 1e-5, 1e-4,
        {"cuda": 1 << 23, "cpu": 1 << 20}, "Elements (n)",
        cuda_expr="$a + $b", np_expr="$a + $b", py_expr="$a + $b"))
_reg(Op("saxpy", "SAXPY (2.5·a + b)", "elementwise", 2, "Scaled vector addition, a classic BLAS level-1 routine.",
        "out[i] = 2.5 * a[i] + b[i]", lambda a, b: 2.5 * _f64(a) + _f64(b), 1e-5, 1e-4,
        {"cuda": 1 << 23, "cpu": 1 << 20}, "Elements (n)",
        cuda_expr="2.5f * $a + $b", np_expr="2.5 * $a + $b", py_expr="2.5 * $a + $b"))
_reg(Op("relu", "ReLU", "elementwise", 1, "Rectified linear unit activation.",
        "out[i] = max(a[i], 0)", lambda a: np.maximum(_f64(a), 0.0), 1e-6, 1e-7,
        {"cuda": 1 << 23, "cpu": 1 << 20}, "Elements (n)",
        cuda_expr="fmaxf($a, 0.0f)", np_expr="np.maximum($a, 0)", py_expr="($a if $a > 0 else 0.0)",
        np_wrong_expr="np.where($a > 0, $a, 0.01 * $a)"))
_reg(Op("sigmoid", "Sigmoid", "elementwise", 1, "Logistic activation function.",
        "out[i] = 1 / (1 + exp(-a[i]))", lambda a: 1.0 / (1.0 + np.exp(-_f64(a))), 1e-5, 1e-6,
        {"cuda": 1 << 23, "cpu": 1 << 20}, "Elements (n)",
        cuda_expr="1.0f / (1.0f + expf(-$a))", cuda_expr_fast="1.0f / (1.0f + __expf(-$a))",
        np_expr="1.0 / (1.0 + np.exp(-$a))", py_expr="1.0 / (1.0 + math.exp(-$a))",
        np_wrong_expr="np.clip(0.2 * $a + 0.5, 0.0, 1.0)"))
_reg(Op("gelu", "GELU (exact, erf)", "elementwise", 1, "Gaussian error linear unit, as used in transformers.",
        "out[i] = 0.5·a[i]·(1 + erf(a[i]/√2))",
        lambda a: 0.5 * _f64(a) * (1.0 + _erf(_f64(a) / math.sqrt(2.0))), 1e-5, 1e-6,
        {"cuda": 1 << 23, "cpu": 1 << 19}, "Elements (n)",
        cuda_expr="0.5f * $a * (1.0f + erff($a * 0.70710678118f))",
        cuda_expr_fast="0.5f * $a * (1.0f + tanhf(0.79788456f * ($a + 0.044715f * $a * $a * $a)))",
        np_expr="0.5 * $a * (1.0 + _erf($a * 0.7071067811865476))", np_prelude=_ERF_PRELUDE,
        py_expr="0.5 * $a * (1.0 + math.erf($a / math.sqrt(2.0)))",
        np_wrong_expr="0.5 * $a * (1.0 + np.tanh(0.7978845608 * ($a + 0.044715 * $a ** 3)))"))
_reg(Op("reduction_sum", "Reduction (sum)", "reduce", 1, "Sums all elements of a vector into one scalar.",
        "out = Σ a[i]", lambda a: np.array([_f64(a).sum()]), 1e-3, 1e-3,
        {"cuda": 1 << 24, "cpu": 1 << 22}, "Elements (n)"))
_reg(Op("softmax", "Row-wise softmax", "rows", 1, f"Softmax over each row of a (rows × {COLS}) matrix.",
        "y[r,j] = exp(x[r,j] - max_r) / Σ_j exp(x[r,j] - max_r)", _softmax_ref, 1e-4, 1e-6,
        {"cuda": 8192, "cpu": 1024}, f"Rows (each {COLS} wide)"))
_reg(Op("matmul", "Matrix multiplication", "matmul", 2, "Dense float32 matrix multiply C = A·B (square matrices).",
        "C[i,j] = Σ_k A[i,k]·B[k,j]", lambda a, b: _f64(a) @ _f64(b), 2e-3, 2e-3,
        {"cuda": 1024, "cpu": 384}, "Matrix dimension (N×N)"))


# ------------------------------------------------------------------------------------------
# Test data
# ------------------------------------------------------------------------------------------
def _case_specs(op: Op, size: int):
    """List of (label, builder(rng)->inputs). The last one is always the main benchmark case."""
    specs = []
    if op.kind in ("elementwise", "reduce"):
        def vec(n, scale=1.0, zeros=False):
            def build(rng):
                if op.kind == "reduce":
                    return (rng.random(n, dtype=np.float32),)
                xs = [(rng.standard_normal(n) * scale).astype(np.float32) for _ in range(op.n_inputs)]
                if zeros:
                    for x in xs:
                        x[::5] = 0.0
                return tuple(xs)
            return build
        for s in sorted(x for x in (1, 7, 1023, 4099) if x < size):
            specs.append((f"n={s}", vec(s)))
        if op.kind == "elementwise":
            specs.append(("stress n=5000 (±20σ, exact zeros)", vec(5000, 20.0, True)))
        specs.append((f"main n={size:,}", vec(size)))
    elif op.kind == "rows":
        def mat(r, c, scale=1.0):
            return lambda rng: ((rng.standard_normal((r, c)) * scale).astype(np.float32),)
        for r, c in ((1, 1), (3, 17), (5, 1000)):
            specs.append((f"{r}×{c}", mat(r, c)))
        specs.append(("stress 4×1024 (±30σ, overflow-prone)", mat(4, COLS, 30.0)))
        specs.append((f"main {size:,}×{COLS}", mat(size, COLS)))
    elif op.kind == "matmul":
        def mm(m, n, k):
            return lambda rng: (rng.standard_normal((m, k)).astype(np.float32),
                                rng.standard_normal((k, n)).astype(np.float32))
        for m, n, k in ((1, 1, 1), (17, 33, 5), (33, 17, 48)):
            specs.append((f"M={m} N={n} K={k}", mm(m, n, k)))
        specs.append((f"main {size}×{size}×{size}", mm(size, size, size)))
    return specs


def case_labels(op: Op, size: int) -> list[str]:
    return [label for label, _ in _case_specs(op, size)]


def make_cases(op: Op, size: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{"name": label, "inputs": build(rng)} for label, build in _case_specs(op, size)]


def out_shape(op: Op, inputs) -> tuple:
    if op.kind == "reduce":
        return (1,)
    if op.kind == "matmul":
        return (inputs[0].shape[0], inputs[1].shape[1])
    return inputs[0].shape


def compare(op: Op, out, ref) -> tuple[bool, float, str]:
    """(ok, max_abs_err, note) of a kernel output against the float64 reference."""
    out = np.asarray(out)
    if out.size != ref.size:
        return False, float("inf"), f"wrong output size {out.size} (expected {ref.size})"
    out = out.astype(np.float64).reshape(ref.shape)
    if not np.all(np.isfinite(out)) and np.all(np.isfinite(ref)):
        bad = int((~np.isfinite(out)).sum())
        return False, float("inf"), f"{bad} non-finite or unwritten output values"
    err = float(np.max(np.abs(out - ref))) if out.size else 0.0
    ok = bool(np.allclose(out, ref, rtol=op.rtol, atol=op.atol))
    return ok, err, "" if ok else f"max abs error {err:.3g} exceeds tolerance (rtol={op.rtol:g}, atol={op.atol:g})"


# ------------------------------------------------------------------------------------------
# Triton expressions + launch sizes for the Triton backend
# ------------------------------------------------------------------------------------------
_TRI = {"vector_add": "$a + $b", "saxpy": "2.5 * $a + $b", "relu": "tl.maximum($a, 0.0)",
        "sigmoid": "1.0 / (1.0 + tl.exp(-$a))", "gelu": "0.5 * $a * (1.0 + tl.erf($a * 0.7071067811865476))"}
for _k, _e in _TRI.items():
    OPS[_k] = replace(OPS[_k], tri_expr=_e)
for _k, _o in list(OPS.items()):
    OPS[_k] = replace(_o, default_size={**_o.default_size, "triton": _o.default_size["cuda"]})


# ------------------------------------------------------------------------------------------
# PyTorch reference (the "trusted implementation") and PyTorch timing
# ------------------------------------------------------------------------------------------
_TORCH = False  # lazy: False = not tried yet, None = unavailable


def get_torch():
    global _TORCH
    if _TORCH is False:
        try:
            import torch
            _TORCH = torch
        except Exception:  # noqa: BLE001
            _TORCH = None
    return _TORCH


def torch_table() -> dict:
    t = get_torch()
    F = t.nn.functional
    return {"vector_add": lambda a, b: a + b, "saxpy": lambda a, b: 2.5 * a + b, "relu": t.relu, "sigmoid": t.sigmoid,
            "gelu": lambda a: F.gelu(a), "reduction_sum": lambda a: t.sum(a).reshape(1),
            "softmax": lambda a: t.softmax(a, dim=1), "matmul": lambda a, b: a @ b}


def reference_name() -> str:
    t = get_torch()
    return f"PyTorch {t.__version__} (float64, CPU)" if t else "NumPy float64 (PyTorch not installed)"


def reference(op: Op, inputs) -> np.ndarray:
    """Trusted reference output as float64: computed with PyTorch when installed, otherwise NumPy."""
    t = get_torch()
    if t is None:
        return op.ref(*inputs)
    ts = [t.from_numpy(np.ascontiguousarray(x)).to(t.float64) for x in inputs]
    return torch_table()[op.key](*ts).numpy()


def throughput(op: Op, size: int, ms) -> dict | None:
    """Achieved memory bandwidth (memory-bound ops) or FLOP rate (matmul): the performance feedback given to the LLM."""
    if not ms or ms <= 0:
        return None
    s = ms / 1e3
    if op.kind == "elementwise":
        return {"value": (op.n_inputs + 1) * size * 4 / s / 1e9, "unit": "GB/s"}
    if op.kind == "reduce":
        return {"value": size * 4 / s / 1e9, "unit": "GB/s"}
    if op.kind == "rows":
        return {"value": 2 * size * COLS * 4 / s / 1e9, "unit": "GB/s"}
    return {"value": 2 * size ** 3 / s / 1e9, "unit": "GFLOP/s"}
