"""Kernel generators. Both expose `propose(attempts, incumbent) -> candidate dict` (or None if exhausted).

* OfflineGenerator – a library of known optimisation strategies; no API key needed. It is
  history-aware: strategies that have produced accepted kernels in this run are tried first.
* LLMGenerator     – asks Claude to write the next kernel given the op contract and the history.
"""
from __future__ import annotations

import random
import re

from . import templates as T
from . import triton_templates as TT
from .ops import Op

# ------------------------------------------------------------------------------------------
# Offline library
# ------------------------------------------------------------------------------------------
def _v(strategy, hypothesis, code, block=256, ept=1, warps=None):
    return dict(strategy=strategy, hypothesis=hypothesis, code=code, block=block, ept=ept, warps=warps)


def build_pool(op: Op, backend: str) -> list[dict]:
    pool: list[dict] = []
    if backend == "triton":
        return TT.pool(op)
    if backend == "cuda":
        if op.kind == "elementwise":
            for b in (64, 128, 512, 1024):
                pool.append(_v("block size retune", f"Try {b} threads/block to change occupancy.",
                               T.cuda_elementwise(op, "one"), b, 1))
            for ept in (2, 4, 8):
                for b in (128, 256, 512):
                    pool.append(_v("grid-stride loop", f"Each thread handles ~{ept} elements, fewer blocks to schedule.",
                                   T.cuda_elementwise(op, "gridstride"), b, ept))
                    pool.append(_v("unrolled strided accesses (ILP)", f"Unroll {ept} independent loads per thread to hide latency.",
                                   T.cuda_elementwise(op, "unroll", ept), b, ept))
            for b in (128, 256, 512):
                pool.append(_v("float4 vectorised memory access", "128-bit loads/stores better saturate memory bandwidth.",
                               T.cuda_elementwise(op, "vec4"), b, 4))
            if op.cuda_expr_fast:
                for b in (256, 512):
                    pool.append(_v("fast-math intrinsics", "Use hardware fast-math functions instead of the precise ones.",
                                   T.cuda_elementwise(op, "one", fast=True), b, 1))
                    pool.append(_v("fast-math + float4", "Combine intrinsic math with vectorised access.",
                                   T.cuda_elementwise(op, "vec4", fast=True), b, 4))
        elif op.kind == "reduce":
            for b in (128, 256, 512, 1024):
                for ept in (4, 8, 16):
                    pool.append(_v("shared-memory tree reduction", "Reduce inside each block in shared memory, one atomic per block.",
                                   T.cuda_reduce("tree"), b, ept))
                    pool.append(_v("warp-shuffle reduction", "Use register shuffles within warps; avoids shared-memory traffic.",
                                   T.cuda_reduce("warp"), b, ept))
                    pool.append(_v("float4 loads + warp shuffle", "Vectorised loads feeding a warp-shuffle reduction.",
                                   T.cuda_reduce("vec4"), b, ept))
        elif op.kind == "rows":
            for b in (128, 256, 512, 1024):
                pool.append(_v("block-per-row shared-memory reduction", "A whole block cooperates on each row.",
                               T.cuda_rows("tree"), b))
                pool.append(_v("warp-shuffle block reductions", "Row max/sum via warp shuffles.", T.cuda_rows("warp"), b))
                pool.append(_v("warp-shuffle + fast exp", "Same, with the __expf intrinsic.", T.cuda_rows("warp_fast"), b))
        else:
            for t in (8, 16, 32):
                pool.append(_v("shared-memory tiling", f"{t}×{t} tiles cut global-memory traffic by {t}×.",
                               T.cuda_matmul("tiled", t), t))
                pool.append(_v("tiling + padded shared memory", "Pad tiles by one column to avoid bank conflicts.",
                               T.cuda_matmul("tiled_pad", t), t))
                if t != 16:
                    pool.append(_v("tile size retune (naive)", f"Naive kernel with {t}×{t} blocks.", T.cuda_matmul("naive", t), t))
    else:  # cpu emulation
        if op.kind == "elementwise":
            pool += [_v("pure-Python loop", "Plain Python loop (expected to be slow).", T.cpu_elementwise(op, "python"), 1)]
            for c in (1 << 14, 1 << 16, 1 << 18):
                pool.append(_v("cache-blocked chunks", f"Process {c:,}-element chunks to stay in cache.", T.cpu_elementwise(op, "chunked", c), 1))
            pool += [_v("float64 compute", "Compute in double precision, then cast.", T.cpu_elementwise(op, "f64"), 1),
                     _v("float16 compute", "Half precision to save bandwidth.", T.cpu_elementwise(op, "half"), 1)]
            if op.np_wrong_expr:
                pool.append(_v("cheap approximation", "Replace the function with a cheaper approximation.", T.cpu_elementwise(op, "wrong"), 1))
        elif op.kind == "reduce":
            for k, (s, h) in {"f64": ("float64 accumulator", "Accumulate in double for accuracy."),
                              "chunked": ("chunked partial sums", "Sum cache-sized chunks, then combine."),
                              "fsum": ("math.fsum", "Exactly-rounded summation."),
                              "dot": ("dot with ones", "Use BLAS dot instead of a reduction."),
                              "wrong_mean": ("mean instead of sum", "Use np.mean."),
                              "wrong_half": ("sample half and double", "Estimate by sampling half the data.")}.items():
                pool.append(_v(s, h, T.CPU_REDUCE[k], 1))
        elif op.kind == "rows":
            for k, (s, h) in {"vec": ("vectorised keepdims", "Remove the Python loop over rows."),
                              "inplace": ("in-place buffers", "Reuse one buffer to cut allocations."),
                              "f64": ("float64 compute", "Compute in double precision."),
                              "chunked": ("row blocks", "Process 128 rows at a time (cache friendly)."),
                              "wrong_nomax": ("skip max subtraction", "Drop the max-subtraction pass to save time.")}.items():
                pool.append(_v(s, h, T.CPU_ROWS[k], 1))
        else:
            for k, (s, h) in {"matmul": ("A @ B (BLAS)", "Use the BLAS-backed matmul operator."),
                              "dot": ("np.dot", "Use np.dot."),
                              "einsum": ("einsum", "Express as an einsum with path optimisation."),
                              "blocked": ("row-blocked matmul", "Multiply 64-row blocks."),
                              "f64": ("float64 matmul", "Double precision BLAS, cast back."),
                              "wrong_transpose": ("transposed B", "Use B.T for better memory access.")}.items():
                pool.append(_v(s, h, T.CPU_MATMUL[k], 1))
    return pool


class OfflineGenerator:
    name = "Offline template library"

    def __init__(self, op: Op, backend: str, seed: int = 0):
        self.rnd = random.Random(seed)
        base = {"cuda": T.cuda_baseline, "triton": TT.baseline}.get(backend, T.cpu_baseline)(op)
        self.pool = [p for p in build_pool(op, backend)
                     if not (p["code"] == base["code"] and p["block"] == base["block"] and p["ept"] == base["ept"])]
        self.rnd.shuffle(self.pool)

    def propose(self, attempts, incumbent):
        if not self.pool:
            return None
        stats: dict[str, list[int]] = {}
        for a in attempts:
            if a.get("source") == "offline":
                w = stats.setdefault(a["strategy"], [0, 0])
                w[1] += 1
                w[0] += int(a.get("accepted", False))
        remaining = {}
        for p in self.pool:
            remaining.setdefault(p["strategy"], []).append(p)

        def score(s):
            w, t = stats.get(s, [0, 0])
            return (w + 1) / (t + 2) + self.rnd.random() * 0.15

        best = max(remaining, key=score)  # history-guided: favour strategies that have already won
        cand = remaining[best][0]
        self.pool.remove(cand)
        return dict(cand, source="offline")


# ------------------------------------------------------------------------------------------
# LLM
# ------------------------------------------------------------------------------------------
def parse_llm_response(text: str) -> dict:
    m = re.search(r"```[a-zA-Z+]*\n(.*?)```", text, re.S)
    if not m:
        raise ValueError("LLM response contained no fenced code block")

    def grab(tag, default=""):
        mm = re.search(rf"^\s*{tag}:\s*(.+)$", text, re.M | re.I)
        return mm.group(1).strip() if mm else default

    def num(tag, default):
        mm = re.search(r"\d+", grab(tag))
        return int(mm.group()) if mm else default

    return dict(strategy=grab("STRATEGY", "LLM proposal")[:80], hypothesis=grab("HYPOTHESIS"),
                block=num("BLOCK", 256), ept=num("EPT", 1), warps=num("WARPS", 0) or None, code=m.group(1).strip() + "\n")


PROVIDERS = {  # label -> (provider kind, default base URL, default model, API-key env var)
    "Groq (OpenAI-compatible)": ("openai", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "Anthropic Claude": ("anthropic", "", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
    "OpenAI / Ollama / other OpenAI-compatible": ("openai", "https://api.openai.com/v1", "gpt-4o", "OPENAI_API_KEY"),
}


def _http_json(url: str, headers: dict, payload: dict, timeout: float = 120.0) -> dict:
    import json
    import time
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json",
                                 "User-Agent": "autonomous-gpu-kernel-engineer/1.0", **headers}, method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {detail}") from None


class LLMGenerator:
    """Asks an LLM for the next kernel, giving it the contract, the current best, performance feedback and the full attempt history.
    provider="anthropic" uses the Anthropic SDK; provider="openai" speaks the OpenAI chat-completions protocol (Groq, OpenAI, Ollama...)."""
    name = "LLM agent"

    def __init__(self, op: Op, backend: str, api_key: str, model: str, provider: str = "openai", base_url: str = "",
                 client=None, http=None, temperature: float = 0.7):
        from .prompts import system_prompt
        self.op, self.backend, self.model, self.provider = op, backend, model, provider
        self.api_key, self.base_url, self.temperature, self.http = api_key, base_url.rstrip("/"), temperature, http or _http_json
        self.system, self.context = system_prompt(op, backend), {}
        self.name = f"LLM agent ({provider}: {model})"
        if provider == "anthropic" and client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
        self.client = client

    def set_context(self, ctx: dict):
        self.context = ctx

    def _complete(self, user: str) -> tuple[str, int]:
        if self.provider == "anthropic":
            resp = self.client.messages.create(model=self.model, max_tokens=4096, system=self.system,
                                               messages=[{"role": "user", "content": user}])
            usage = getattr(resp, "usage", None)
            return ("".join(getattr(b, "text", "") for b in resp.content),
                    (getattr(usage, "input_tokens", 0) + getattr(usage, "output_tokens", 0)) if usage else 0)
        data = self.http(self.base_url + "/chat/completions", {"Authorization": f"Bearer {self.api_key}"},
                         {"model": self.model, "temperature": self.temperature, "max_tokens": 4096,
                          "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": user}]})
        return data["choices"][0]["message"]["content"], (data.get("usage") or {}).get("total_tokens", 0)

    def propose(self, attempts, incumbent):
        from .prompts import user_prompt
        text, tokens = self._complete(user_prompt(self.op, self.backend, attempts, incumbent, self.context))
        cand = parse_llm_response(text)
        cand.update(tokens=tokens, source="llm")
        return cand
