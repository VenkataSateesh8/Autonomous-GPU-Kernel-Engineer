"""The agent's accept/reject rule: correct AND at least `threshold_pct` faster than the current best."""
from __future__ import annotations

REASON_LABELS = {
    "baseline": "Baseline",
    "accepted": "Accepted",
    "below_threshold": "Faster, below threshold",
    "slower": "Not faster",
    "incorrect": "Incorrect output",
    "compile_error": "Compile error",
    "timeout": "Timed out",
    "error": "Runtime error",
    "generation_error": "Generation failed",
}
REASON_ICONS = {
    "baseline": "🔵", "accepted": "✅", "below_threshold": "🟡", "slower": "⚪",
    "incorrect": "🟠", "compile_error": "🔴", "timeout": "⏱️", "error": "⚫", "generation_error": "⚠️",
}


def reason_text(reason: str) -> str:
    return f"{REASON_ICONS.get(reason, '')} {REASON_LABELS.get(reason, reason)}"


def speedup_pct(best_ms, cand_ms):
    if not best_ms or not cand_ms or best_ms <= 0:
        return None
    return (best_ms - cand_ms) / best_ms * 100.0


def classify(res: dict, threshold_pct: float, is_baseline: bool = False) -> dict:
    """Turn a worker result into {reason, accepted, speedup_pct, explanation}."""
    def out(reason, accepted, sp, text):
        return {"reason": reason, "accepted": accepted, "speedup_pct": sp, "explanation": text}

    if res.get("timeout"):
        return out("timeout", False, None, res.get("error", "Timed out."))
    if res.get("fatal"):
        return out("error", False, None, f"Worker crashed: {res['fatal']}")
    if not res.get("compiled"):
        return out("compile_error", False, None, "Failed to compile: " + res.get("compile_error", "unknown error")[:300])
    if not res.get("correct"):
        return out("incorrect", False, None, "Failed correctness: " + (res.get("error") or "output mismatch"))
    cand = res.get("runtime_ms")
    if not cand or cand <= 0:
        return out("error", False, None, "No benchmark time was recorded.")
    if is_baseline:
        return out("baseline", True, None, f"Verified correct; baseline runtime {cand:.4f} ms becomes the current best.")
    best = res.get("incumbent_ms")
    sp = speedup_pct(best, cand)
    if sp is None:
        return out("error", False, None, "Could not time the current best kernel for comparison.")
    if sp >= threshold_pct - 1e-9:
        return out("accepted", True, sp,
                   f"Correct and {sp:.2f}% faster than the current best ({cand:.4f} vs {best:.4f} ms); needs ≥ {threshold_pct:g}%.")
    if sp > 0:
        return out("below_threshold", False, sp,
                   f"Correct but only {sp:.2f}% faster ({cand:.4f} vs {best:.4f} ms); needs ≥ {threshold_pct:g}%.")
    return out("slower", False, sp, f"Correct but {abs(sp):.2f}% slower than the current best ({cand:.4f} vs {best:.4f} ms).")
