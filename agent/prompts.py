"""Prompts for the LLM kernel generator: the op contract, performance feedback on the current best, and the attempt history."""
from __future__ import annotations

from .decision import REASON_LABELS
from .ops import Op, throughput

_CUDA_CONTRACT = {
    "elementwise": ('extern "C" __global__ void kernel({ins}, float* out, int n)\n'
                    "Launch: 1-D grid of ceil(n / (BLOCK * EPT)) blocks, BLOCK threads each. EPT is ONLY used to size the grid, "
                    "so if EPT > 1 each thread must process EPT elements (grid-stride loop, unrolled loop, or vector loads)."),
    "reduce": ('extern "C" __global__ void kernel(const float* x, float* out, int n)\n'
               "out[0] is zeroed before launch and must hold the sum of x[0..n). Launch: 1-D grid of ceil(n / (BLOCK * EPT)) "
               "blocks of BLOCK threads (EPT only sizes the grid)."),
    "rows": ('extern "C" __global__ void kernel(const float* x, float* y, int rows, int cols)\n'
             "Row-major rows x cols. Launch: grid = rows blocks (one block per row), BLOCK threads each (32..1024)."),
    "matmul": ('extern "C" __global__ void kernel(const float* A, const float* B, float* C, int M, int N, int K)\n'
               "Row-major C[M,N] = A[M,K] * B[K,N]. Launch: block = (BLOCK, BLOCK) with BLOCK in {8,16,32}, "
               "grid = (ceil(N/BLOCK), ceil(M/BLOCK))."),
}
_TRITON_HINTS = {
    "elementwise": "Knobs: BLOCK_SIZE (power of 2), num_warps (1-16), several tiles per program (2-D tile or loop), masks for the tail.",
    "reduce": "Knobs: BLOCK_SIZE, tiles per program (fewer atomics), tl.sum then tl.atomic_add into a zeroed 1-element output.",
    "rows": "One program per row; BLOCK = next_power_of_2(cols); mask with other=-inf; try num_warps and tl.exp2.",
    "matmul": "Tiled tl.dot kernel; use tl.dot(a, b, input_precision='ieee') so float32 accuracy matches the reference; tune BLOCK_M/N/K and num_warps.",
}


def system_prompt(op: Op, backend: str) -> str:
    names = ["a", "b"][: op.n_inputs] if op.kind in ("elementwise", "matmul") else ["x"]
    if backend == "cuda":
        ins = ", ".join(f"const float* {n}" for n in ["a", "b"][: op.n_inputs])
        contract = _CUDA_CONTRACT[op.kind].replace("{ins}", ins)
        rules = ("- Single CUDA C++ source for NVRTC. Do not #include host headers. float32 only.\n"
                 "- Must be correct for ANY size (including sizes that are not multiples of BLOCK or 4) and for large-magnitude inputs.\n"
                 "- The function must be named `kernel`.")
        fmt_extra = ""
    elif backend == "triton":
        contract = (f"Python module with @triton.jit kernel(s) and a wrapper `def kernel({', '.join(names)}) -> torch.Tensor`.\n"
                    "Inputs are contiguous float32 CUDA torch tensors; the wrapper allocates and returns a NEW float32 tensor of the right shape.\n"
                    f"Pre-imported (no import statements needed): torch, triton, tl (triton.language), np, math.\n{_TRITON_HINTS[op.kind]}")
        rules = ("- Never modify the input tensors. Must be correct for ANY shape (tails handled with masks) and large-magnitude inputs.\n"
                 "- Use constexpr for block sizes; set num_warps explicitly in the launch. The wrapper must be named `kernel`.")
        fmt_extra = "WARPS: <integer num_warps used in the launch>\n"
    else:
        contract = ("def kernel(" + ", ".join(names) + ") -> numpy.ndarray   # inputs are float32 NumPy arrays; `np`, `math` are pre-imported; scipy available")
        rules = ("- Pure NumPy/SciPy/Python. Never modify the input arrays.\n"
                 "- Must be correct for any shape and for large-magnitude inputs. The function must be named `kernel`.")
        fmt_extra = ""
    return (f"You are an expert GPU/HPC kernel engineer working inside an autonomous optimisation loop.\n"
            f"Operation: {op.title} - {op.description}\nMath: {op.formula}\n"
            f"Tolerance vs a trusted PyTorch float64 reference: rtol={op.rtol:g}, atol={op.atol:g}.\n\nKernel contract:\n{contract}\n\n"
            f"Rules:\n{rules}\n"
            "- A candidate is accepted only if it is correct AND at least 1% faster than the current best.\n"
            "- Use the performance feedback you are given (runtime, achieved throughput, failures) to decide what to change next.\n\n"
            "Reply in EXACTLY this format, nothing else:\n"
            "STRATEGY: <short name of the optimisation>\nHYPOTHESIS: <one sentence on why it should be faster>\n"
            f"BLOCK: <integer launch block size / tile>\nEPT: <integer elements per thread or tiles per program, 1 if unused>\n{fmt_extra}"
            "```\n<full kernel source>\n```")


def _fmt_tp(op: Op, size, ms) -> str:
    t = throughput(op, size, ms) if size else None
    return f", {t['value']:.1f} {t['unit']}" if t else ""


def user_prompt(op: Op, backend: str, attempts: list[dict], incumbent: dict, ctx: dict | None = None) -> str:
    ctx, size = ctx or {}, (ctx or {}).get("size")
    bound = ("memory-bandwidth-bound: higher GB/s is better, so improve coalescing / vectorisation / bytes moved per thread"
             if op.kind != "matmul" else "compute-bound: higher GFLOP/s is better, so improve tiling, data reuse and occupancy")
    lines = ["PERFORMANCE FEEDBACK",
             f"- Device: {ctx.get('device') or 'unknown'}; problem size {size:,}" if size else f"- Device: {ctx.get('device') or 'unknown'}",
             f"- Current best: {incumbent['id']} [{incumbent['strategy']}] {incumbent['runtime_ms']:.4f} ms"
             f"{_fmt_tp(op, size, incumbent['runtime_ms'])}; block={incumbent['block']} ept={incumbent['ept']} warps={incumbent.get('warps')}"]
    if ctx.get("torch_ms"):
        lines.append(f"- PyTorch reference implementation: {ctx['torch_ms']:.4f} ms"
                     f"{_fmt_tp(op, size, ctx['torch_ms'])} -> current best is {ctx['torch_ms'] / incumbent['runtime_ms']:.2f}x vs PyTorch")
    lines += [f"- This operation is {bound}.", "", "CURRENT BEST SOURCE", "```", incumbent["code"].strip(), "```", "",
              "PREVIOUS ATTEMPTS (oldest first)"]
    hist = [a for a in attempts if a["id"] not in ("baseline",)][-12:]
    if not hist:
        lines.append("- none yet")
    for a in hist:
        r, extra = a["reason"], ""
        if r in ("accepted", "below_threshold", "slower") and a.get("speedup_pct") is not None:
            extra = f" ({a['runtime_ms']:.4f} ms{_fmt_tp(op, size, a['runtime_ms'])}; {a['speedup_pct']:+.1f}% vs best at the time)"
        elif r in ("compile_error", "incorrect", "error"):
            extra = f": {(a.get('error') or a.get('compile_error') or '')[:160]}"
        lines.append(f"- {a['id']} [{a['strategy']}] block={a['block']} ept={a['ept']} warps={a.get('warps')} -> {REASON_LABELS.get(r, r)}{extra}")
    lines += ["", "Propose ONE new kernel that differs meaningfully from everything tried, building on what worked "
                  "and avoiding the failures above."]
    return "\n".join(lines)
