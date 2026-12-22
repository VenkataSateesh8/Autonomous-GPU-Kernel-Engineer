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
!git clone https://github.com/VenkataSateesh8/Autonomous-GPU-Kernel.git
%cd Autonomous-GPU-Kernel
!pip install -q -r requirements-gpu.txt -r requirements-dev.txt
```
Colab already provides PyTorch (CUDA) and normally Triton, so they are not reinstalled.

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
!pip install -q nvidia-cuda-nvrtc-cu12
!python tools/check_cuda_templates.py
```
These confirm the sources compile; correctness and speed on the T4 are measured by the agent itself.

## 6. Launch the dashboard
```python
!npm install -g localtunnel
!streamlit run app.py --server.port 8501 --server.headless true &>/content/streamlit.log &
!curl -s https://ipv4.icanhazip.com
!npx localtunnel --port 8501
```
Open the printed URL and enter the IP address from the `curl` line as the tunnel password. In the sidebar, "Triton GPU kernels" and "CUDA C GPU kernels" should now appear and the Tesla T4 should be named. If you prefer ngrok: `!pip install pyngrok`, store the token as a Colab secret, and call `ngrok.connect(8501)`.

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
| Session lost | Colab runtimes expire; re-run steps 2-6 and re-download results earlier. |
