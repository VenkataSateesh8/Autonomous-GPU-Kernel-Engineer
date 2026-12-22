# Architecture

One codebase runs in two environments. The app detects what is available at start-up and offers only the backends that can run:

| Backend | Needs | Used on |
|---|---|---|
| Triton GPU kernels | NVIDIA GPU + PyTorch (CUDA) + `triton` | Google Colab (Tesla T4) |
| CUDA C GPU kernels | NVIDIA GPU + CuPy (NVRTC) | Google Colab (Tesla T4) |
| CPU emulation (NumPy) | nothing extra | Streamlit Community Cloud, any laptop |

## Execution flow

```mermaid
flowchart LR
    UI["Streamlit UI<br/>app.py, ui.py"] --> E["engine.run_agent"]
    E --> G{"Generator"}
    G -- offline --> OG["OfflineGenerator<br/>templates.py, triton_templates.py"]
    G -- LLM --> LG["LLMGenerator<br/>prompts.py -> Groq / Claude / OpenAI-compatible"]
    E --> S["sandbox.run_worker<br/>one subprocess per candidate, with timeout"]
    S --> W["worker.py"]
    W --> B{"Backend (backends.py)"}
    B --> CPU["CpuBackend (NumPy)"]
    B --> CUDA["CudaBackend (CuPy + NVRTC)"]
    B --> TRI["TritonBackend (PyTorch + Triton)"]
    W --> R["ops.reference<br/>PyTorch float64, or NumPy fallback"]
    W --> D["decision.classify"]
    D --> E
    E --> ST[("store.py<br/>data/runs/*.json, data/registry.json")]
```

## One agent run
1. **Inputs:** operation, problem size, number of kernels, backend, generator (offline library or LLM).
2. **Baseline:** the straightforward kernel for that backend (or the stored best from the registry) is compiled, checked and timed first. The PyTorch implementation is timed too, for the speedup-vs-PyTorch figure.
3. **Generate:** the generator proposes the next kernel. The LLM generator is given the contract, the current best code, runtime and achieved GB/s or GFLOP/s, and every previous attempt including errors. The offline generator picks strategies it has not tried yet.
4. **Compile and run:** `sandbox.run_worker` starts a separate Python process (`worker.py`) with a timeout, so a crash or hang cannot take the app down.
5. **Correctness:** output is compared with the reference on several shapes plus a stress case, within the operation's tolerance.
6. **Benchmark:** candidate and current best are timed interleaved so drift affects both equally.
7. **Decision** (`decision.classify`) returns one of: `baseline`, `accepted`, `below_threshold`, `slower`, `incorrect`, `compile_error`, `timeout`, `error`, `generation_error`. A kernel is accepted only if it is correct and at least the threshold (default 1%) faster than the current best.
8. **Persist:** the run is saved to `data/runs/<run_id>.json`; the best kernel per operation and backend goes to `data/registry.json` and seeds the next run.
9. **Stop** at the requested kernel count, or earlier with the "stop after N kernels without improvement" setting.

## Modules
| File | Role |
|---|---|
| `app.py`, `ui.py` | Streamlit app: sidebar settings, live run view, registry, past runs, recorded T4 history tab |
| `agent/ops.py` | The 8 operations (vector add, SAXPY, ReLU, sigmoid, GELU, reduction sum, softmax, matmul), PyTorch/NumPy reference, throughput |
| `agent/templates.py`, `agent/triton_templates.py` | Baseline and variant kernels for CPU/CUDA C and Triton |
| `agent/generators.py`, `agent/prompts.py` | Offline generator, LLM generator (Groq default, Anthropic, any OpenAI-compatible API), prompts |
| `agent/backends.py` | `CpuBackend`, `CudaBackend`, `TritonBackend` |
| `agent/sandbox.py`, `agent/worker.py` | Subprocess isolation, environment probe, compile/run/check/benchmark |
| `agent/decision.py`, `agent/engine.py`, `agent/store.py` | Accept/reject logic, the agent loop, persistence |
| `tools/` | Template checks (`check_triton_templates.py`, `check_cuda_templates.py`) and `summarize_runs.py` |
| `tests/` | Automated tests (see the README) |

## Data files
* `data/recorded_t4_history.json`: recorded Tesla T4 / Triton experiments (tracked in Git).
* `data/runs/`, `data/registry.json`: created by the app at run time (ignored by Git). On Streamlit Cloud they are temporary and reset when the app restarts.

## Safety model
LLM-generated code runs in a separate process with a timeout, with the inputs checked for modification. This limits accidents, but it is **not a security sandbox**. Do not point the app at an LLM provider or share a deployment publicly with a live API key you do not want used by others.
