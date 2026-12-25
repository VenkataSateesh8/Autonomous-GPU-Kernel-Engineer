# Autonomous GPU Kernel Engineer

![tests](https://github.com/VenkataSateesh8/A-GPU-Kernel-Engineer/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

An AI agent that does a GPU kernel engineer's job: it **generates** kernels (with an LLM or an offline strategy library), **compiles and runs** them, **verifies correctness** against a PyTorch reference, **benchmarks** them, and **keeps only a kernel that is correct and at least 1% faster** than the current best. An interactive Streamlit dashboard shows every step.
                            a-gpu-kernel-engineer-rhmlfgqc9z8sgjtgfdpm9s
**Live CPU demo:** <https://a-gpu-kernel-engineer-rhmlfgqc9z8sgjtgfdpm9s.streamlit.app/> (CPU emulation only; no GPU on Streamlit Cloud)
**GPU runs:** Google Colab, Tesla T4: see [docs/COLAB_SETUP.md](docs/COLAB_SETUP.md)

<!-- Uncomment after adding the images to docs/images/ (see "Screenshots" in the review notes)
![Agent run](docs/images/01-agent-run.png)
![Results and best kernel](docs/images/02-results.png)
-->

## One codebase, two environments
| | Google Colab (GPU) | Streamlit Community Cloud (CPU) |
|---|---|---|
| Hardware | NVIDIA Tesla T4 | CPU only |
| Kernel backends | Triton GPU, CUDA C (CuPy + NVRTC), CPU | CPU emulation (NumPy) |
| Generator | Offline library, or LLM via Groq / Claude / OpenAI-compatible API (optional) | Offline strategy library (no API key) |
| Install | `requirements-gpu.txt` | `requirements.txt` |
| Timings are | real GPU timings | CPU timings (never compare with GPU) |

The app detects the environment at start-up and only offers the backends that can run. No code changes are needed between the two.

## How it works
| Step | Where |
|---|---|
| 1. Choose operation, size, and how many kernels to generate | Agent tab |
| 2. Trusted reference | `agent/ops.py`: PyTorch float64 (NumPy fallback if PyTorch is absent) |
| 3. Generate a kernel | `agent/generators.py`: offline library or LLM |
| 4. Compile and run in an isolated process with a timeout | `agent/sandbox.py`, `agent/worker.py` |
| 5. Correctness on several shapes plus a stress case | `agent/worker.py`, `agent/ops.py` |
| 6. Benchmark candidate vs best (interleaved), and PyTorch | `agent/worker.py` |
| 7. Accept only if correct and >= 1% faster | `agent/decision.py` |
| 8. Save run history and the best kernel | `agent/store.py` |

The LLM is shown the current best code, its runtime and achieved GB/s or GFLOP/s, the PyTorch timing, and every earlier attempt including errors. Details and a flow diagram: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Operations:** vector addition, SAXPY, ReLU, sigmoid, GELU, reduction sum, softmax, matrix multiplication.
**Metrics:** correctness, execution time, speedup vs baseline and vs PyTorch, reliability (share of kernels that compiled), and the full optimisation history.

## Quick start (CPU, any OS)
```bash
git clone https://github.com/VenkataSateesh8/A-GPU-Kernel-Engineer.git
cd A-GPU-Kernel-Engineer
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
GPU: follow [docs/COLAB_SETUP.md](docs/COLAB_SETUP.md). To enable the LLM generator set `GROQ_API_KEY` (or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`) or paste the key in the sidebar; it is only held in memory.

## Recorded results (Tesla T4, Triton, vector addition, 1,048,576 float32 elements)
* Baseline Triton (block 128, 4 warps): **0.0545 ms**.
* 36 generation attempts: 13 correct but none reached the 1% threshold (closest: generation 9, +0.86%), 3 failed validation or compilation, and 20 (generations 14-33) have no individual records.
* So the baseline stayed the best kernel: the correctness and 1% gates worked as designed.

Full tables, environment details and a place for new Colab results: [docs/RESULTS.md](docs/RESULTS.md).

## Testing
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
* On a CPU-only install (no PyTorch): 18 tests pass and the PyTorch/Triton test module is skipped.
* With PyTorch and Triton installed: all 34 tests run, including a check that every Triton template gives correct results in Triton's CPU interpreter.
* `python tools/check_triton_templates.py --compile --interpret` checks every Triton template without needing a GPU.

## Repository layout
```
app.py, ui.py            Streamlit app
agent/                   ops, templates, generators, prompts, backends, worker, engine, store, decision
tools/                   template checks, summarize_runs.py
tests/                   automated tests
data/                    recorded_t4_history.json (tracked); runs/ and registry.json (generated, ignored)
docs/                    ARCHITECTURE.md, COLAB_SETUP.md, RESULTS.md, images/
requirements*.txt        light CPU / GPU extras / dev
```

## Security notes
LLM-generated code is executed on the machine running the app, in a separate process with a timeout. This is not a security sandbox: run it only with an LLM provider and on a machine you trust, and do not expose a public deployment that holds your API key. Never commit keys (`.env` and `.streamlit/secrets.toml` are git-ignored).

## License
MIT: see [LICENSE](LICENSE).
