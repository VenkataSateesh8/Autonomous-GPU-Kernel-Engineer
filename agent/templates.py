"""Kernel source templates for the baselines and the offline generator (CUDA C and NumPy)."""
from __future__ import annotations

from .ops import Op


def _subst(expr: str, sub: dict) -> str:
    for k, v in sub.items():
        expr = expr.replace("$" + k, v)
    return expr


# =========================================================================================
# CUDA
# =========================================================================================
def cuda_elementwise(op: Op, style: str, ept: int = 1, fast: bool = False) -> str:
    names = ["a", "b"][: op.n_inputs]
    sig = ", ".join(f"const float* __restrict__ {n}" for n in names) + ", float* __restrict__ out, int n"
    expr = op.cuda_expr_fast if (fast and op.cuda_expr_fast) else op.cuda_expr

    def ex(idx: str) -> str:
        return _subst(expr, {n: f"{n}[{idx}]" for n in names})

    pre, head = "", 'extern "C" __global__ void kernel(' + sig + ") {\n"
    if style == "one":
        body = "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) out[i] = " + ex("i") + ";\n"
    elif style == "gridstride":
        body = ("    int stride = gridDim.x * blockDim.x;\n"
                "    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)\n"
                "        out[i] = " + ex("i") + ";\n")
    elif style == "unroll":
        pre = f"#define EPT {ept}\n"
        body = ("    int base = blockIdx.x * blockDim.x * EPT + threadIdx.x;\n    #pragma unroll\n"
                "    for (int k = 0; k < EPT; ++k) {\n        int i = base + k * blockDim.x;\n"
                "        if (i < n) out[i] = " + ex("i") + ";\n    }\n")
    elif style == "vec4":
        loads = "".join(f"        float4 v_{n} = reinterpret_cast<const float4*>({n})[i];\n" for n in names)
        comps = "".join(f"        r.{c} = " + _subst(expr, {n: f"v_{n}.{c}" for n in names}) + ";\n" for c in "xyzw")
        body = ("    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    int n4 = n >> 2;\n    if (i < n4) {\n"
                + loads + "        float4 r;\n" + comps +
                "        reinterpret_cast<float4*>(out)[i] = r;\n    }\n"
                "    if (i < (n & 3)) {\n        int j = (n4 << 2) + i;\n        out[j] = " + ex("j") + ";\n    }\n")
    else:
        raise ValueError(style)
    return pre + head + body + "}\n"


_REDUCE_ATOMIC = """extern "C" __global__ void kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}
"""
_REDUCE_TREE = """extern "C" __global__ void kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    __shared__ float sdata[1024];
    int tid = threadIdx.x;
    float sum = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) sum += x[i];
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, sdata[0]);
}
"""
_WARP_TAIL = """    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) atomicAdd(out, sum);
    }
}
"""
_REDUCE_WARP = """extern "C" __global__ void kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    float sum = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sum += x[i];
""" + _WARP_TAIL
_REDUCE_VEC4 = """extern "C" __global__ void kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    float sum = 0.0f;
    int n4 = n >> 2;
    int gt = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = gt; i < n4; i += stride) {
        float4 v = x4[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    if (gt < (n & 3)) sum += x[(n4 << 2) + gt];
""" + _WARP_TAIL


def cuda_reduce(style: str) -> str:
    return {"atomic": _REDUCE_ATOMIC, "tree": _REDUCE_TREE, "warp": _REDUCE_WARP, "vec4": _REDUCE_VEC4}[style]


_ROWS_SIG = 'extern "C" __global__ void kernel(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {\n'
_ROWS_SERIAL = _ROWS_SIG + """    if (threadIdx.x != 0) return;
    const float* xr = x + (long long)blockIdx.x * cols;
    float* yr = y + (long long)blockIdx.x * cols;
    float m = -3.0e38f;
    for (int j = 0; j < cols; ++j) m = fmaxf(m, xr[j]);
    float s = 0.0f;
    for (int j = 0; j < cols; ++j) s += expf(xr[j] - m);
    for (int j = 0; j < cols; ++j) yr[j] = expf(xr[j] - m) / s;
}
"""
_ROWS_TREE = _ROWS_SIG + """    __shared__ float sdata[1024];
    int tid = threadIdx.x;
    const float* xr = x + (long long)blockIdx.x * cols;
    float* yr = y + (long long)blockIdx.x * cols;
    float m = -3.0e38f;
    for (int j = tid; j < cols; j += blockDim.x) m = fmaxf(m, xr[j]);
    sdata[tid] = m;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    m = sdata[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) sum += expf(xr[j] - m);
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    sum = sdata[0];
    for (int j = tid; j < cols; j += blockDim.x) yr[j] = expf(xr[j] - m) / sum;
}
"""
_ROWS_WARP = """__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_max(float v) {
    __shared__ float red[32];
    __shared__ float bc;
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = (lane < (blockDim.x >> 5)) ? red[lane] : -3.0e38f;
    if (wid == 0) v = warp_max(v);
    if (threadIdx.x == 0) bc = v;
    __syncthreads();
    return bc;
}
__device__ float block_sum(float v) {
    __shared__ float red[32];
    __shared__ float bc;
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) bc = v;
    __syncthreads();
    return bc;
}
""" + _ROWS_SIG + """    const float* xr = x + (long long)blockIdx.x * cols;
    float* yr = y + (long long)blockIdx.x * cols;
    float m = -3.0e38f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) m = fmaxf(m, xr[j]);
    m = block_max(m);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) sum += EXPF(xr[j] - m);
    sum = block_sum(sum);
    for (int j = threadIdx.x; j < cols; j += blockDim.x) yr[j] = EXPF(xr[j] - m) / sum;
}
"""


def cuda_rows(style: str) -> str:
    if style == "serial":
        return _ROWS_SERIAL
    if style == "tree":
        return _ROWS_TREE
    if style == "warp":
        return "#define EXPF expf\n" + _ROWS_WARP
    if style == "warp_fast":
        return "#define EXPF __expf\n" + _ROWS_WARP
    raise ValueError(style)


_MM_SIG = ('extern "C" __global__ void kernel(const float* __restrict__ A, const float* __restrict__ B, '
           'float* __restrict__ C, int M, int N, int K) {\n')
_MM_NAIVE = _MM_SIG + """    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}
"""
_MM_TILED = _MM_SIG + """    __shared__ float As[TILE][TILE + PAD];
    __shared__ float Bs[TILE][TILE + PAD];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + threadIdx.x;
        int bk = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
"""


def cuda_matmul(style: str, tile: int) -> str:
    if style == "naive":
        return _MM_NAIVE
    pad = 1 if style == "tiled_pad" else 0
    return f"#define TILE {tile}\n#define PAD {pad}\n" + _MM_TILED


def cuda_baseline(op: Op) -> dict:
    if op.kind == "elementwise":
        return dict(code=cuda_elementwise(op, "one"), block=256, ept=1)
    if op.kind == "reduce":
        return dict(code=cuda_reduce("atomic"), block=256, ept=1)
    if op.kind == "rows":
        return dict(code=cuda_rows("serial"), block=32, ept=1)
    return dict(code=cuda_matmul("naive", 16), block=16, ept=1)


# =========================================================================================
# NumPy ("CPU emulation")
# =========================================================================================
def _names(op: Op):
    return ["a", "b"][: op.n_inputs]


def cpu_elementwise(op: Op, style: str, chunk: int = 65536) -> str:
    names = _names(op)
    args = ", ".join(names)
    pre = op.np_prelude

    def ex(sub: dict, wrong: bool = False) -> str:
        return _subst(op.np_wrong_expr if wrong else op.np_expr, sub)

    ident = {n: n for n in names}
    if style == "vec":
        return f"{pre}def kernel({args}):\n    return {ex(ident)}\n"
    if style == "chunked":
        sl = {n: f"{n}[s:e]" for n in names}
        return (f"{pre}def kernel({args}):\n    out = np.empty_like(a)\n    C = {chunk}\n"
                f"    for s in range(0, a.shape[0], C):\n        e = s + C\n        out[s:e] = {ex(sl)}\n    return out\n")
    if style == "f64":
        up = {n: f"{n}.astype(np.float64)" for n in names}
        return f"{pre}def kernel({args}):\n    return ({ex(up)}).astype(np.float32)\n"
    if style == "python":
        sub = {"a": "x", "b": "y"}
        zipped = ", ".join(f"{n}.tolist()" for n in names)
        vars_ = ", ".join({"a": "x", "b": "y"}[n] for n in names)
        return (f"def kernel({args}):\n    return np.array([{_subst(op.py_expr, sub)} for {vars_} in "
                f"zip({zipped})], dtype=np.float32)\n").replace("for x in zip(a.tolist())", "for x in a.tolist()")
    if style == "half":  # wrong: float16 precision loss
        lo = {n: f"{n}.astype(np.float16)" for n in names}
        return f"{pre}def kernel({args}):\n    return ({ex(lo)}).astype(np.float32)\n"
    if style == "wrong":
        return f"{pre}def kernel({args}):\n    return {ex(ident, wrong=True)}\n"
    raise ValueError(style)


CPU_REDUCE = {
    "vec": "def kernel(a):\n    return np.sum(a)\n",
    "f64": "def kernel(a):\n    return np.sum(a, dtype=np.float64)\n",
    "chunked": ("def kernel(a):\n    C = 1 << 18\n    return sum(float(np.sum(a[s:s + C], dtype=np.float64)) "
                "for s in range(0, a.shape[0], C))\n"),
    "fsum": "def kernel(a):\n    return math.fsum(a.tolist())\n",
    "dot": "def kernel(a):\n    return np.dot(a, np.ones_like(a))\n",
    "wrong_mean": "def kernel(a):\n    return np.mean(a)\n",
    "wrong_half": "def kernel(a):\n    return 2.0 * np.sum(a[: a.shape[0] // 2])\n",
}
CPU_ROWS = {
    "loop": ("def kernel(x):\n    out = np.empty_like(x)\n    for i in range(x.shape[0]):\n"
             "        e = np.exp(x[i] - x[i].max())\n        out[i] = e / e.sum()\n    return out\n"),
    "vec": ("def kernel(x):\n    e = np.exp(x - x.max(axis=1, keepdims=True))\n"
            "    return e / e.sum(axis=1, keepdims=True)\n"),
    "inplace": ("def kernel(x):\n    y = x - x.max(axis=1, keepdims=True)\n    np.exp(y, out=y)\n"
                "    y /= y.sum(axis=1, keepdims=True)\n    return y\n"),
    "f64": ("def kernel(x):\n    z = x.astype(np.float64)\n    e = np.exp(z - z.max(axis=1, keepdims=True))\n"
            "    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)\n"),
    "chunked": ("def kernel(x):\n    out = np.empty_like(x)\n    R = 128\n    for s in range(0, x.shape[0], R):\n"
                "        b = x[s:s + R]\n        e = np.exp(b - b.max(axis=1, keepdims=True))\n"
                "        out[s:s + R] = e / e.sum(axis=1, keepdims=True)\n    return out\n"),
    "wrong_nomax": ("def kernel(x):\n    e = np.exp(x)\n    return e / e.sum(axis=1, keepdims=True)\n"),
}
CPU_MATMUL = {
    "rowloop": ("def kernel(A, B):\n    out = np.empty((A.shape[0], B.shape[1]), dtype=np.float32)\n"
                "    for i in range(A.shape[0]):\n        out[i] = A[i] @ B\n    return out\n"),
    "matmul": "def kernel(A, B):\n    return A @ B\n",
    "dot": "def kernel(A, B):\n    return np.dot(A, B)\n",
    "einsum": "def kernel(A, B):\n    return np.einsum('ik,kj->ij', A, B, optimize=True)\n",
    "blocked": ("def kernel(A, B):\n    out = np.empty((A.shape[0], B.shape[1]), dtype=np.float32)\n    R = 64\n"
                "    for s in range(0, A.shape[0], R):\n        out[s:s + R] = A[s:s + R] @ B\n    return out\n"),
    "f64": "def kernel(A, B):\n    return (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)\n",
    "wrong_transpose": "def kernel(A, B):\n    return A @ B.T\n",
}


def cpu_baseline(op: Op) -> dict:
    if op.kind == "elementwise":
        code = cpu_elementwise(op, "vec")
    elif op.kind == "reduce":
        code = CPU_REDUCE["vec"]
    elif op.kind == "rows":
        code = CPU_ROWS["loop"]
    else:
        code = CPU_MATMUL["rowloop"]
    return dict(code=code, block=1, ept=1)
