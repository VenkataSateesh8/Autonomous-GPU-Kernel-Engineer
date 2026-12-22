"""Persistence: one JSON file per run plus a registry of the best verified kernel per (operation, backend)."""
from __future__ import annotations

import json
import os
from pathlib import Path


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "runs").mkdir(parents=True, exist_ok=True)

    # ---- runs ----
    def save_run(self, run: dict) -> None:
        p = self.root / "runs" / f"{run['run_id']}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, p)

    def list_runs(self) -> list[dict]:
        out = []
        for p in sorted((self.root / "runs").glob("*.json"), reverse=True):
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
                out.append({"run_id": r["run_id"], "created": r.get("created"), "op": r["config"]["op_key"],
                            "backend": r["config"]["backend"], "n_kernels": r["config"]["n_kernels"],
                            "best_id": r.get("best_id"), "speedup_x": (r.get("summary") or {}).get("speedup_x")})
            except Exception:  # noqa: BLE001
                continue
        return out

    def load_run(self, run_id: str) -> dict:
        return json.loads((self.root / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))

    # ---- registry ----
    @property
    def _reg_path(self) -> Path:
        return self.root / "registry.json"

    def registry(self) -> dict:
        try:
            return json.loads(self._reg_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def key(op_key: str, backend: str) -> str:
        return f"{op_key}|{backend}"

    def best(self, op_key: str, backend: str) -> dict | None:
        e = self.registry().get(self.key(op_key, backend))
        return e["versions"][-1] if e and e.get("versions") else None

    def add_version(self, op_key: str, backend: str, device: str, version: dict) -> int:
        reg = self.registry()
        e = reg.setdefault(self.key(op_key, backend), {"op": op_key, "backend": backend, "versions": []})
        e["device"] = device
        version = dict(version, version=len(e["versions"]) + 1)
        e["versions"].append(version)
        tmp = self._reg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self._reg_path)
        return version["version"]
