"""Triton kernel templates (baseline + variants the offline generator can emit).

Candidate contract for the Triton backend: a Python module with a function `kernel(*tensors)` that takes float32 CUDA
torch tensors and returns a torch tensor. `torch`, `triton`, `tl`, `np`, `math` are pre-imported.
"""
from __future__ import annotations

from .ops import Op


def _sub(expr: str, names) -> str:
    for n in names:
        expr = expr.replace("$" + n, n)
    return expr


def elementwise(op: Op, style: str, block: int, warps: int, extra: int = 1) -> str:
    names = ["a", "b"][: op.n_inputs]
    ptrs = ", ".join(f"{n}_ptr" for n in names)
    expr = _sub(op.tri_expr, names)
    arglist = ", ".join(names)
    if style == "one":
        head = ("@triton.jit\ndef _k(" + ptrs + ", out_ptr, n, BLOCK: tl.constexpr):\n"
                "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    mask = offs < n\n")
        loads = "".join(f"    {x} = tl.load({x}_ptr + offs, mask=mask)\n" for x in names)
        body = f"    tl.store(out_ptr + offs, {expr}, mask=mask)\n"
        grid, kw = f"triton.cdiv(n, {block})", f"BLOCK={block}"
    elif style == "tile":  # `extra` blocks handled by one program as a 2-D tile
        head = ("@triton.jit\ndef _k(" + ptrs + ", out_ptr, n, BLOCK: tl.constexpr, UNROLL: tl.constexpr):\n"
                "    base = tl.program_id(0) * BLOCK * UNROLL\n"
                "    offs = base + tl.arange(0, UNROLL)[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]\n    mask = offs < n\n")
        loads = "".join(f"    {x} = tl.load({x}_ptr + offs, mask=mask)\n" for x in names)
        body = f"    tl.store(out_ptr + offs, {expr}, mask=mask)\n"
        grid, kw = f"triton.cdiv(n, {block * extra})", f"BLOCK={block}, UNROLL={extra}"
    elif style == "gridstride":  # each program loops over tiles; `extra` tiles per program on average
        head = ("@triton.jit\ndef _k(" + ptrs + ", out_ptr, n, BLOCK: tl.constexpr):\n"
                "    pid = tl.program_id(0)\n    nprog = tl.num_programs(0)\n"
                "    for start in range(pid * BLOCK, n, nprog * BLOCK):\n"
                "        offs = start + tl.arange(0, BLOCK)\n        mask = offs < n\n")
        loads = "".join(f"        {x} = tl.load({x}_ptr + offs, mask=mask)\n" for x in names)
        body = f"        tl.store(out_ptr + offs, {expr}, mask=mask)\n"
        grid, kw = f"triton.cdiv(n, {block * extra})", f"BLOCK={block}"
    else:
        raise ValueError(style)
    wrap = (f"\n\ndef kernel({arglist}):\n    out = torch.empty_like(a)\n    n = a.numel()\n"
            f"    _k[({grid},)]({ptrs.replace('_ptr', '')}, out, n, {kw}, num_warps={warps})\n    return out\n")
    return head + loads + body + wrap


def reduce_sum(block: int, iters: int, warps: int) -> str:
    return ("@triton.jit\ndef _k(x_ptr, out_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):\n"
            "    base = tl.program_id(0) * BLOCK * ITERS\n    acc = tl.zeros((BLOCK,), dtype=tl.float32)\n"
            "    for i in tl.static_range(ITERS):\n        offs = base + i * BLOCK + tl.arange(0, BLOCK)\n"
            "        acc += tl.load(x_ptr + offs, mask=offs < n, other=0.0)\n"
            "    tl.atomic_add(out_ptr, tl.sum(acc, axis=0))\n\n\n"
            "def kernel(x):\n    out = torch.zeros(1, dtype=torch.float32, device=x.device)\n    n = x.numel()\n"
            f"    _k[(triton.cdiv(n, {block * iters}),)](x, out, n, BLOCK={block}, ITERS={iters}, num_warps={warps})\n    return out\n")


def softmax_rows(warps: int, exp2: bool = False) -> str:
    num = "tl.exp2(x * 1.4426950408889634)" if exp2 else "tl.exp(x)"
    return ("@triton.jit\ndef _k(x_ptr, y_ptr, cols, BLOCK: tl.constexpr):\n    row = tl.program_id(0)\n"
            "    offs = tl.arange(0, BLOCK)\n    mask = offs < cols\n"
            "    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=float('-inf'))\n"
            f"    x = x - tl.max(x, axis=0)\n    num = {num}\n    den = tl.sum(num, axis=0)\n"
            "    tl.store(y_ptr + row * cols + offs, num / den, mask=mask)\n\n\n"
            "def kernel(x):\n    rows, cols = x.shape\n    y = torch.empty_like(x)\n"
            f"    _k[(rows,)](x, y, cols, BLOCK=triton.next_power_of_2(cols), num_warps={warps})\n    return y\n")


def matmul(bm: int, bn: int, bk: int, warps: int) -> str:
    return ("@triton.jit\ndef _k(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):\n"
            "    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)\n    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)\n"
            "    rk = tl.arange(0, BLOCK_K)\n    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
            "    for k in range(0, tl.cdiv(K, BLOCK_K)):\n        kk = k * BLOCK_K + rk\n"
            "        a = tl.load(a_ptr + rm[:, None] * K + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)\n"
            "        b = tl.load(b_ptr + kk[:, None] * N + rn[None, :], mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)\n"
            "        acc += tl.dot(a, b, input_precision='ieee')\n"
            "    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))\n\n\n"
            "def kernel(a, b):\n    M, K = a.shape\n    N = b.shape[1]\n    c = torch.empty((M, N), dtype=torch.float32, device=a.device)\n"
            f"    _k[(triton.cdiv(M, {bm}), triton.cdiv(N, {bn}))](a, b, c, M, N, K, BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk}, num_warps={warps})\n    return c\n")


def baseline(op: Op) -> dict:
    """Straightforward Triton kernel. Elementwise matches the project's recorded baseline (BLOCK=128, 4 warps)."""
    if op.kind == "elementwise":
        return dict(code=elementwise(op, "one", 128, 4), block=128, ept=1, warps=4)
    if op.kind == "reduce":
        return dict(code=reduce_sum(1024, 1, 4), block=1024, ept=1, warps=4)
    if op.kind == "rows":
        return dict(code=softmax_rows(4), block=1024, ept=1, warps=4)
    return dict(code=matmul(32, 32, 32, 4), block=32, ept=1, warps=4)


def pool(op: Op) -> list[dict]:
    def v(strategy, hyp, code, block, ept=1, warps=None):
        return dict(strategy=strategy, hypothesis=hyp, code=code, block=block, ept=ept, warps=warps)
    out: list[dict] = []
    if op.kind == "elementwise":
        for b in (64, 256, 512, 1024, 2048):
            for w in (1, 2, 4, 8):
                out.append(v("BLOCK_SIZE / num_warps retune", f"BLOCK={b} with {w} warps changes occupancy and per-thread work.",
                             elementwise(op, "one", b, w), b, 1, w))
        for b in (128, 256, 512):
            for u in (2, 4, 8):
                out.append(v("several tiles per program (2-D tile)", f"Each program handles {u} blocks: fewer programs, more memory parallelism per thread.",
                             elementwise(op, "tile", b, 4, u), b, u, 4))
        for b in (256, 512, 1024):
            for e in (2, 4, 8):
                out.append(v("grid-stride loop", f"Each program loops over ~{e} tiles, reducing launch overhead.",
                             elementwise(op, "gridstride", b, 4, e), b, e, 4))
    elif op.kind == "reduce":
        for b, it, w in [(256, 4, 4), (512, 4, 4), (1024, 4, 4), (1024, 8, 4), (1024, 16, 8), (2048, 4, 8), (2048, 8, 8), (512, 16, 4), (4096, 4, 8), (256, 16, 2)]:
            out.append(v("block sum + atomic, several tiles per program", f"BLOCK={b}, {it} tiles per program: fewer atomics, better bandwidth.",
                         reduce_sum(b, it, w), b, it, w))
    elif op.kind == "rows":
        for w in (1, 2, 8, 16):
            out.append(v("num_warps retune (one program per row)", f"{w} warps per row.", softmax_rows(w), 1024, 1, w))
        for w in (2, 4, 8):
            out.append(v("exp2-based softmax", "exp2 with a pre-scaled argument maps to a faster hardware instruction.", softmax_rows(w, True), 1024, 1, w))
    else:
        for bm, bn, bk, w in [(16, 16, 16, 1), (32, 32, 16, 2), (32, 64, 32, 4), (64, 32, 32, 4), (64, 64, 16, 4), (64, 64, 32, 4),
                              (64, 64, 32, 8), (128, 64, 32, 8), (64, 128, 32, 8), (128, 128, 16, 8)]:
            out.append(v("tiled tl.dot (tile retune)", f"{bm}x{bn} output tile, BLOCK_K={bk}, {w} warps: better data reuse.", matmul(bm, bn, bk, w), bm, 1, w))
    return out
