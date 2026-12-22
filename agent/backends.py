"""Execution backends. A backend compiles a candidate, runs it on test inputs, and times it.

* CudaBackend – compiles CUDA C with NVRTC through CuPy and launches on a real GPU.
* CpuBackend  – "CPU emulation": candidates are NumPy functions. Same agent loop, no GPU required.
"""
from __future__ import annotations

import importlib.util
import math
import os
import platform
import sys
import tempfile
import time
import uuid

import numpy as np

from .ops import Op, get_torch, out_shape, torch_table


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


class CudaBackend:
    name = "cuda"

    def __init__(self):
        import cupy as cp
        self.cp = cp
        props = cp.cuda.runtime.getDeviceProperties(0)
        self.device = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])

    def compile(self, op: Op, cand: dict):
        mod = self.cp.RawModule(code=cand["code"], options=("--std=c++14",))
        return mod.get_function("kernel")  # compilation happens here

    def prepare(self, op: Op, inputs):
        cp = self.cp
        return {"inputs": inputs, "dev": [cp.asarray(x) for x in inputs],
                "out": cp.zeros(out_shape(op, inputs), dtype=cp.float32)}

    def _launch(self, fn, op: Op, cand: dict, ctx):
        cp = self.cp
        block, ept = int(cand.get("block", 256)), int(cand.get("ept", 1))
        dev, out, inputs = ctx["dev"], ctx["out"], ctx["inputs"]
        if op.kind in ("elementwise", "reduce"):
            if not 32 <= block <= 1024 or not 1 <= ept <= 64:
                raise ValueError(f"invalid launch config block={block} ept={ept} (block 32..1024, ept 1..64)")
            n = inputs[0].size
            fn((max(1, _ceil(n, block * ept)),), (block,), (*dev, out, np.int32(n)))
        elif op.kind == "rows":
            if not 32 <= block <= 1024:
                raise ValueError(f"invalid block {block} (32..1024)")
            rows, cols = inputs[0].shape
            fn((rows,), (block,), (dev[0], out, np.int32(rows), np.int32(cols)))
        else:  # matmul
            if not 4 <= block <= 32:
                raise ValueError(f"invalid tile {block} (4..32)")
            m, k = inputs[0].shape
            n = inputs[1].shape[1]
            fn((_ceil(n, block), _ceil(m, block)), (block, block),
               (dev[0], dev[1], out, np.int32(m), np.int32(n), np.int32(k)))

    def _reset(self, op: Op, ctx):
        ctx["out"].fill(0.0 if op.kind == "reduce" else float("nan"))  # NaN exposes unwritten elements

    def run(self, fn, op: Op, cand: dict, ctx) -> np.ndarray:
        self._reset(op, ctx)
        self._launch(fn, op, cand, ctx)
        self.cp.cuda.Device().synchronize()
        return self.cp.asnumpy(ctx["out"])

    def time_once(self, fn, op: Op, cand: dict, ctx) -> float:
        cp = self.cp
        self._reset(op, ctx)
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        self._launch(fn, op, cand, ctx)
        end.record()
        end.synchronize()
        return float(cp.cuda.get_elapsed_time(start, end))


class CpuBackend:
    name = "cpu"

    def __init__(self):
        self.device = f"CPU ({platform.processor() or platform.machine()}) · NumPy {np.__version__}"

    def compile(self, op: Op, cand: dict):
        ns = {"np": np, "math": math, "__name__": "candidate"}
        exec(compile(cand["code"], "<candidate>", "exec"), ns)  # noqa: S102 - candidate code is executed by design
        fn = ns.get("kernel")
        if not callable(fn):
            raise ValueError("candidate must define a function named `kernel`")
        return fn

    def prepare(self, op: Op, inputs):
        return {"inputs": inputs}

    def run(self, fn, op: Op, cand: dict, ctx) -> np.ndarray:
        copies = [x.copy() for x in ctx["inputs"]]
        out = fn(*copies)
        for c, x in zip(copies, ctx["inputs"]):
            if not np.array_equal(c, x):
                raise ValueError("kernel modified its input arrays (not allowed)")
        return np.asarray(out)

    def time_once(self, fn, op: Op, cand: dict, ctx) -> float:
        t = time.perf_counter()
        fn(*ctx["inputs"])
        return (time.perf_counter() - t) * 1e3


TRITON_HEADER = "import math\nimport numpy as np\nimport torch\nimport triton\nimport triton.language as tl\n\n"


class TritonBackend:
    """Triton kernels launched through PyTorch tensors. Candidate = Python module defining `kernel(*tensors) -> tensor`.
    Needs a CUDA GPU. (TRITON_INTERPRET=1 runs the kernels on CPU for correctness tests only; timings are then meaningless.)"""
    name = "triton"

    def __init__(self):
        import torch
        import triton
        self.torch = torch
        self.interpret = os.environ.get("TRITON_INTERPRET") == "1"
        if torch.cuda.is_available():
            self.dev, gpu = "cuda", torch.cuda.get_device_name(0)
        elif self.interpret:
            self.dev, gpu = "cpu", "CPU (Triton interpreter, testing only)"
        else:
            raise RuntimeError("the Triton backend needs a CUDA GPU")
        self.device = f"{gpu} · Triton {triton.__version__} · PyTorch {torch.__version__}"
        self._dir = tempfile.mkdtemp(prefix="kga_triton_")

    def compile(self, op: Op, cand: dict):
        name = "cand_" + uuid.uuid4().hex[:8]
        path = os.path.join(self._dir, name + ".py")  # Triton's JIT needs the source in a real file
        with open(path, "w", encoding="utf-8") as f:
            f.write(TRITON_HEADER + cand["code"])
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        fn = getattr(mod, "kernel", None)
        if not callable(fn):
            raise ValueError("candidate must define a function named `kernel`")
        return fn

    def prepare(self, op: Op, inputs):
        return {"inputs": inputs, "dev": [self.torch.from_numpy(x).to(self.dev) for x in inputs]}

    def _sync(self):
        if self.dev == "cuda":
            self.torch.cuda.synchronize()

    def run(self, fn, op: Op, cand: dict, ctx) -> np.ndarray:
        before = [t.clone() for t in ctx["dev"]]
        out = fn(*ctx["dev"])
        self._sync()
        if not isinstance(out, self.torch.Tensor):
            raise ValueError("kernel must return a torch.Tensor")
        if any(not self.torch.equal(b, t) for b, t in zip(before, ctx["dev"])):
            raise ValueError("kernel modified its input tensors (not allowed)")
        return out.detach().cpu().numpy()

    def time_once(self, fn, op: Op, cand: dict, ctx) -> float:
        if self.dev == "cuda":
            s, e = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
            s.record()
            fn(*ctx["dev"])
            e.record()
            e.synchronize()
            return float(s.elapsed_time(e))
        t = time.perf_counter()
        fn(*ctx["dev"])
        return (time.perf_counter() - t) * 1e3


def make_torch_timer(op: Op, inputs, use_cuda: bool):
    """Return a callable timing the PyTorch float32 implementation of `op` once (ms), or None if unavailable."""
    torch = get_torch()
    if torch is None:
        return None
    dev = "cuda" if use_cuda else "cpu"
    if use_cuda and not torch.cuda.is_available():
        return None
    fn, ts = torch_table()[op.key], [torch.from_numpy(x).to(dev) for x in inputs]

    def once() -> float:
        if dev == "cuda":
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn(*ts)
            e.record()
            e.synchronize()
            return float(s.elapsed_time(e))
        t = time.perf_counter()
        fn(*ts)
        return (time.perf_counter() - t) * 1e3
    return once


def get_backend(name: str):
    if name == "triton":
        return TritonBackend()
    if name == "cuda":
        return CudaBackend()
    if name == "cpu":
        return CpuBackend()
    raise ValueError(f"unknown backend {name!r}")
