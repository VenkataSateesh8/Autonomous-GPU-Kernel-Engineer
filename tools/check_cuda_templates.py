"""Compile every CUDA template the offline generator can emit with NVRTC (no GPU needed) to catch syntax errors.

    pip install nvidia-cuda-nvrtc-cu12 && python tools/check_cuda_templates.py
This verifies that the sources COMPILE; correctness on a real GPU is checked by the agent at run time.
"""
import ctypes, glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent.generators import build_pool
from agent import templates as T
from agent.ops import OPS


def load():
    paths = glob.glob("/usr/local/lib/python3*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*") + \
            glob.glob(os.path.join(sys.prefix, "lib/python3*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*"))
    for name in paths + ["libnvrtc.so", "libnvrtc.so.12", "nvrtc64_120_0.dll"]:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def compile_src(lib, src, arch=b"--gpu-architecture=compute_70"):
    prog = ctypes.c_void_p()
    assert lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"k.cu", 0, None, None) == 0
    opts = (ctypes.c_char_p * 2)(arch, b"--std=c++14")
    rc = lib.nvrtcCompileProgram(prog, 2, opts)
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, buf)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return rc == 0, buf.value.decode(errors="replace")


def main():
    lib = load()
    if lib is None:
        print("libnvrtc not found; skipping"); return 2
    seen, bad = set(), 0
    for key, op in OPS.items():
        for name, c in [("baseline", T.cuda_baseline(op))] + [(p["strategy"], p) for p in build_pool(op, "cuda")]:
            if c["code"] in seen:
                continue
            seen.add(c["code"])
            ok, log = compile_src(lib, c["code"])
            print(f"{'OK ' if ok else 'FAIL'} {key:14s} {name}")
            if not ok:
                bad += 1; print(log[:600])
    print(f"{len(seen)} distinct kernels, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
