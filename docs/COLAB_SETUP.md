# Running on Google Colab (Tesla T4 GPU)

Streamlit Community Cloud has no GPU, so real Triton / CUDA runs are done on Colab. It is the same code as the Streamlit Cloud deployment; the app simply detects the GPU and offers the GPU backends.

> The commands below follow the standard Colab workflow. Re-check them on your own runtime and fix the steps if a library version changed.

## 1. Select the GPU
`Runtime` > `Change runtime type` > Hardware accelerator **T4 GPU** > Save. Then confirm:
```python
!nvidia-smi
```

## 2. Get the code and install the GPU extras
```python
!git clone https://github.com/VenkataSateesh8/A-GPU-Kernel-Engineer.git
%cd A-GPU-Kernel-Engineer
!pip install -q -r requirements-dev.txt
!pip list | grep -i cupy
```
Colab already provides PyTorch (CUDA), Triton and normally CuPy, so they are not reinstalled. Install CuPy only if `pip list` shows none, and install only ONE CuPy package matching the CUDA version in `nvidia-smi` (for example `!pip install -q cupy-cuda13x` for CUDA 13).

## 3. Verify that the GPU backends are available
```python
import torch, triton, cupy
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
print("triton", triton.__version__)
print("cupy", cupy.__version__, "| CUDA runtime", cupy.cuda.runtime.runtimeGetVersion())
```
Save this output (or a screenshot) for `docs/RESULTS.md`: it documents the exact environment.

## 4. Optional: Groq API key (LLM kernel generation)
Add the key under the Colab key icon (Secrets) as `GROQ_API_KEY` and enable notebook access, then:
```python
from google.colab import userdata
import os
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
```
Never paste a key into a cell that you save or share. Without a key use the offline strategy library.

## 5. Optional checks
```python
!python -m pytest -q
!python tools/check_triton_templates.py --compile
```
These confirm the sources compile; correctness and speed on the T4 are measured by the agent itself.

## 6. Launch the dashboard
The dashboard does not appear inside the notebook. It opens in a **separate browser tab** through a public link. Run each block in its own cell.

Start Streamlit and check it is up (the check should print `ok`):
```python
import subprocess, time
subprocess.Popen(["streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"],
                 stdout=open("/content/streamlit.log", "w"), stderr=subprocess.STDOUT)
time.sleep(8)
!curl -s localhost:8501/_stcore/health
```
Create a public link with Cloudflare's free quick tunnel (no account needed). It returns immediately and prints the link:
```python
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
!chmod +x cloudflared
import re
subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:8501"], stdout=open("/content/cf.log", "w"), stderr=subprocess.STDOUT)
time.sleep(10)
print(re.findall(r"https://[-a-z0-9]+\.trycloudflare\.com", open("/content/cf.log").read())[:1])
```
Open the printed `https://....trycloudflare.com` link in a new browser tab. In the sidebar you should see the Tesla T4 named and the "Triton GPU kernels" and "CUDA C GPU kernels" backends.

The link is public while it runs: do not enter an API key in a dashboard you have shared with anyone. If the link does not appear, run `!cat /content/cf.log`. An alternative is `from google.colab import output; output.serve_kernel_port_as_window(8501)`. Do not leave `npx localtunnel` running: it blocks the notebook and often never prints a link.

## 7. Collect results
After runs, print a table and add it to `docs/RESULTS.md`:
```python
!python tools/summarize_runs.py --backend triton
```
Colab storage is temporary. Download `data/runs/` and `data/registry.json` (or copy to Google Drive) before the session ends.

## Troubleshooting
| Symptom | Fix |
|---|---|
| Only "CPU emulation" is offered | The runtime has no GPU (step 1), or `triton` / `cupy` failed to import (step 3). Restart the Streamlit process after installing. |
| `libnvrtc` / NVRTC errors from CuPy | Install the CuPy build that matches the CUDA version shown by `nvidia-smi` (`cupy-cuda12x` or `cupy-cuda11x`). |
| Groq `429` errors | Rate limit on the free tier; wait, lower the kernel count, or use the offline generator. |
| "Two CuPy packages" warning, or a `cuda-bindings` conflict | Uninstall every CuPy package (`pip uninstall -y cupy-cuda12x cupy-cuda13x`), then install only the one matching your CUDA version. |
| Tunnel link shows `502 Bad Gateway` | Streamlit is not running: restart it (step 6). Do not run `pkill` after starting it. |
| Session lost | Colab runtimes expire; re-run steps 2-6 and re-download results earlier. |
