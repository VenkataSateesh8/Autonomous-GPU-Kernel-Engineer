"""Check every Triton template the offline generator can emit, without needing a GPU.

    python tools/check_triton_templates.py --compile      # compile each kernel for a Tesla T4 (sm_75) with Triton's compiler
    python tools/check_triton_templates.py --interpret    # run each kernel in Triton's CPU interpreter vs the PyTorch reference

--compile proves the sources are valid Triton for the GPU target; --interpret proves they compute the right answer.
Timing and real-GPU behaviour are only measured by the agent at run time.  Options: --ops vector_add,softmax  --arch 75
"""
import argparse
import importlib.util
import os
import re
import sys
import tempfile
import warnings

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
SIZES = {"elementwise": 3000, "reduce": 9000, "rows": 8, "matmul": 40}


def candidates(op):
    from agent import triton_templates as TT
    seen = set()
    for name, c in [("baseline", TT.baseline(op))] + [(p["strategy"], p) for p in TT.pool(op)]:
        if c["code"] not in seen:
            seen.add(c["code"])
            yield name, c


def run_interpret(ops):
    os.environ["TRITON_INTERPRET"] = "1"
    from agent.worker import evaluate
    bad = n = 0
    for op in ops:
        for name, c in candidates(op):
            r = evaluate({"op": op.key, "backend": "triton", "size": SIZES[op.kind], "seed": 0, "repeats": 1, "budget_s": 1,
                          "candidate": {k: c[k] for k in ("code", "block", "ept")}, "incumbent": None})
            n += 1
            if not r["correct"]:
                bad += 1
                print(f"FAIL {op.key:14s} {name}: {(r.get('compile_error') or r.get('error') or '')[:300]}")
    print(f"{n} kernels run in the interpreter, {bad} failed")
    return bad


HEADER = "import math\nimport numpy as np\nimport torch\nimport triton\nimport triton.language as tl\n\n"


def run_compile(ops, arch):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.jit import JITFunction
    bad = n = 0
    d = tempfile.mkdtemp()
    for op in ops:
        for i, (name, c) in enumerate(candidates(op)):
            path = os.path.join(d, f"k_{op.key}_{i}.py")
            open(path, "w").write(HEADER + c["code"])
            spec = importlib.util.spec_from_file_location(f"k_{op.key}_{i}", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            consts = {"BLOCK": 1024, **{k: int(v) for k, v in re.findall(r"\b([A-Z_]+)=(\d+)", c["code"])}}  # softmax BLOCK is computed at launch
            warps = int(re.search(r"num_warps=(\d+)", c["code"]).group(1))
            for fn in [v for v in vars(mod).values() if isinstance(v, JITFunction)]:
                sig, cx = {}, {}
                for pname in fn.arg_names:
                    if pname.endswith("_ptr"):
                        sig[pname] = "*fp32"
                    elif pname in consts:
                        sig[pname], cx[pname] = "constexpr", consts[pname]
                    else:
                        sig[pname] = "i32"
                n += 1
                try:
                    triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cx), target=GPUTarget("cuda", arch, 32),
                                   options={"num_warps": warps})
                except Exception as e:  # noqa: BLE001
                    bad += 1
                    print(f"FAIL {op.key:14s} {name}: {type(e).__name__}: {str(e)[:300]}")
    print(f"{n} kernels compiled for sm_{arch}, {bad} failed")
    return bad


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--interpret", action="store_true")
    ap.add_argument("--ops", default="")
    ap.add_argument("--arch", type=int, default=75)
    a = ap.parse_args()
    if not (a.compile or a.interpret):
        ap.error("choose --compile and/or --interpret")
    if a.interpret:
        os.environ["TRITON_INTERPRET"] = "1"   # must be set before triton is imported
    from agent.ops import OPS
    keys = [k for k in a.ops.split(",") if k] or list(OPS)
    ops = [OPS[k] for k in keys if OPS[k].tri_expr or OPS[k].kind != "elementwise"]
    bad = 0
    if a.interpret:
        bad += run_interpret(ops)
    if a.compile:
        bad += run_compile(ops, a.arch)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
