"""Run the evaluation worker in a subprocess with a timeout."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .worker import MARK

ROOT = Path(__file__).resolve().parent.parent


def run_worker(task: dict, timeout: float = 180.0) -> dict:
    try:
        p = subprocess.run([sys.executable, "-m", "agent.worker"], input=json.dumps(task), capture_output=True,
                           text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"timeout": True, "error": f"Timed out after {timeout:g}s (infinite loop or too slow)."}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    tail = (p.stderr or p.stdout or "").strip()[-400:]
    return {"fatal": f"worker exited with code {p.returncode} and no result. {tail}"}


def probe(timeout: float = 90.0) -> dict:
    return run_worker({"mode": "probe"}, timeout)
