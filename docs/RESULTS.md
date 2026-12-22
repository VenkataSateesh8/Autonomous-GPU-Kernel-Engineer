# Results and benchmarks

This page separates **recorded** results (from `data/recorded_t4_history.json`) from results you add after new runs.
Nothing here is an estimate: if a number is not recorded, it is marked n/a or left blank.

## 1. Recorded environment
| Item | Value |
|---|---|
| GPU | NVIDIA Tesla T4 (compute capability 7.5, about 14.56 GB) |
| PyTorch / Triton / CUDA / Python | 2.11.0+cu130 / 3.6.0 / 13.0 / 3.13 |
| Data type, input size | float32, 1,048,576 elements |
| Operation | Vector Addition (Triton) |

These are recorded details, not live measurements.

## 2. Recorded Triton experiments on the Tesla T4
Baseline kernel: **Baseline Triton**, block size 128, 4 warps, **0.054522 ms**, correctness passed.
Acceptance rule: a candidate must be correct and at least 1% faster than the best kernel.

**Outcome:** 36 generation attempts; 13 candidates were correct but none reached the 1% improvement, so the baseline stayed the best kernel. 3 candidates failed.
Generations 14-33 (20 attempts) have no individual records, so their timings and results are not shown.

### Correct candidates (generations 1-13)
| Gen | Block | Warps | Vector size | Time (ms) | Improvement (%) as recorded | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 256 | 8 | 4 | 0.055869 | -2.4360 | Rejected (below 1% threshold) |
| 2 | 1024 | 8 | 1 | 0.057369 | -5.2260 | Rejected (below 1% threshold) |
| 3 | 64 | 2 | 2 | 0.054558 | +0.0108 | Rejected (below 1% threshold) |
| 4 | 256 | 4 | 8 | 0.056347 | -3.3032 | Rejected (below 1% threshold) |
| 5 | 128 | 4 | 2 | 0.054829 | -0.5174 | Rejected (below 1% threshold) |
| 6 | 256 | 4 | 2 | 0.057228 | -4.8476 | Rejected (below 1% threshold) |
| 7 | 256 | 8 | 4 | 0.057090 | -4.6699 | Rejected (below 1% threshold) |
| 8 | 256 | 8 | 4 | 0.057004 | -4.5308 | Rejected (below 1% threshold) |
| 9 | 128 | 4 | 1 | 0.054112 | +0.8590 | Rejected (below 1% threshold) |
| 10 | 128 | 4 | 1 | 0.054710 | -0.1818 | Rejected (below 1% threshold) |
| 11 | 128 | 4 | 1 | 0.054834 | -0.5479 | Rejected (below 1% threshold) |
| 12 | 128 | 4 | 2 | 0.055246 | -1.3611 | Rejected (below 1% threshold) |
| 13 | 128 | 4 | 4 | 0.057178 | -4.6947 | Rejected (below 1% threshold) |

The closest candidate was generation 9 (+0.8590%), below the 1% threshold. The improvement column is the value recorded at the time; each run was measured against its own reference, so it can differ slightly from a recomputation against the baseline time above.

### Failed candidates
| Gen | Block | Warps | Failure |
|---:|---:|---:|---|
| 34 | 256 | 8 | tl.arange argument was not a compile-time constant. |
| 35 | 1024 | 8 | Unsupported tl.num_warps attribute. |
| 36 | n/a | n/a | Candidate parser rejected import statements. |

These failures were stopped by the validation and correctness gates, which is the intended behaviour.

## 3. Agent runs (add your measured results here)
Run the agent on the Colab Tesla T4 (see [COLAB_SETUP.md](COLAB_SETUP.md)), then generate the table from the saved runs:

```
python tools/summarize_runs.py --backend triton
```

Paste the output below, and keep one table per backend. Delete this note once real rows exist.

| Run | Operation | Backend | Size | Generated | Correct | Accepted | Baseline (ms) | Best (ms) | vs baseline | PyTorch (ms) | vs PyTorch | Best strategy |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| | | | | | | | | | | | | |

Also record: the LLM provider and model used (or "offline strategy library"), the seed, and the date.

## 4. How to read the numbers
* **vs baseline**: baseline time divided by best time (above 1.00x is faster).
* **vs PyTorch**: PyTorch float32 time on the same device divided by best time.
* Timings are only comparable for the same operation, backend, size and machine. CPU timings (Streamlit Cloud) must never be mixed with GPU timings (Colab T4).
