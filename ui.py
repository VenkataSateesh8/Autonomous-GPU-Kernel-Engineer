"""Streamlit rendering helpers: attempts table, runtime chart, and the full result view."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent.decision import REASON_LABELS, reason_text

COLORS = {  # status colours: always paired with icon + text in tables / legend
    "baseline": "#257de0", "accepted": "#0aac23", "below_threshold": "#fbb315", "slower": "#8c8c8c",
    "incorrect": "#f18a59", "compile_error": "#dc3c3d", "timeout": "#dc3c3d", "error": "#5a5a5a",
    "generation_error": "#5a5a5a",
}


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # noqa: BLE001
        return False


def attempts_df(attempts: list[dict]) -> pd.DataFrame:
    rows = []
    for a in attempts:
        note = a.get("explanation") or ""
        rows.append({
            "Kernel": a["id"], "Strategy": a.get("strategy", ""), "Block": a.get("block"), "EPT": a.get("ept"), "Warps": a.get("warps"),
            "Outcome": reason_text(a["reason"]), "Runtime (ms)": a.get("runtime_ms"),
            "Best before (ms)": a.get("incumbent_ms"), "Δ vs best (%)": a.get("speedup_pct"),
            "Max abs err": a.get("max_abs_err") if a.get("correct") or a.get("compiled") else None, "Details": note,
        })
    return pd.DataFrame(rows)


TABLE_CFG = {
    "Runtime (ms)": st.column_config.NumberColumn(format="%.4f"),
    "Best before (ms)": st.column_config.NumberColumn(format="%.4f"),
    "Δ vs best (%)": st.column_config.NumberColumn(format="%+.2f"),
    "Max abs err": st.column_config.NumberColumn(format="%.2e"),
    "Details": st.column_config.TextColumn(width="large"),
}


def show_table(attempts, container=st):
    container.dataframe(attempts_df(attempts), hide_index=True, width="stretch", column_config=TABLE_CFG)


def runtime_chart(attempts: list[dict], dark: bool) -> go.Figure:
    """Measured runtime per benchmarked kernel, coloured by outcome, with the best-so-far step line."""
    ink2 = "#9c9c9c" if dark else "#666666"
    ring = "#0e1117" if dark else "#ffffff"
    bench = [a for a in attempts if a.get("runtime_ms") and a["reason"] != "registry"]
    fig = go.Figure()
    seen = set()
    for a in bench:
        r = a["reason"]
        fig.add_bar(x=[a["id"]], y=[a["runtime_ms"]], marker=dict(color=COLORS.get(r, "#888"), line=dict(color=ring, width=2)),
                    name=REASON_LABELS.get(r, r), legendgroup=r, showlegend=r not in seen,
                    hovertemplate=f"<b>{a['id']}</b> {a.get('strategy', '')}<br>%{{y:.4f}} ms<br>{REASON_LABELS.get(r, r)}<extra></extra>")
        seen.add(r)
    best, xs, ys = None, [], []
    for a in attempts:
        if a["accepted"] and a.get("runtime_ms"):
            best = a["runtime_ms"]
        if a["id"] not in ("registry",) and best:
            xs.append(a["id"])
            ys.append(best)
    if len(xs) > 1:
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=ink2, width=2, dash="dot", shape="hv"),
                        name="Best so far (as measured when accepted)", hoverinfo="skip")
    fig.update_layout(height=340, margin=dict(l=8, r=8, t=30, b=8), barmode="group", bargap=0.35,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="system-ui, sans-serif", size=12, color=ink2),
                      legend=dict(orientation="h", y=1.15, x=0), yaxis_title="Runtime (ms) — lower is better")
    fig.update_xaxes(showgrid=False, type="category")
    fig.update_yaxes(gridcolor="#303030" if dark else "#e7e7e7", rangemode="tozero")
    return fig


def render_result(run: dict, dark: bool, key: str = "res"):
    attempts, s = run["attempts"], run.get("summary")
    cfg = run["config"]
    if not s:
        st.warning("This run did not complete.")
        for n in run.get("notes", []):
            st.caption(n)
        show_table(attempts)
        return
    best = next(a for a in attempts if a["id"] == run["best_id"])
    if best["id"] == "baseline":
        st.warning("**No generated kernel beat the baseline** (correct and ≥ "
                   f"{cfg['threshold_pct']:g}% faster). The baseline remains the best kernel.")
    else:
        origin = "from the registry (previous run)" if best["source"] == "registry" else f"**{best['id']}** · {best['strategy']}"
        st.success(f"**Best kernel: {origin}** — {s['speedup_x']:.2f}× faster than the baseline "
                   f"({s['baseline_ms']:.4f} ms → {s['best_ms']:.4f} ms).")
    m = st.columns(5)
    m[0].metric("Kernels generated", s["n_generated"])
    m[1].metric("Correct", s["n_correct"], f"{s.get('correct_rate_pct', 0):.0f}% of generated", delta_color="off")
    m[2].metric("Accepted", s["n_accepted"], help="Correct AND faster than the then-current best by the threshold.")
    m[3].metric("Baseline", f"{s['baseline_ms']:.4f} ms")
    m[4].metric("Best", f"{s['best_ms']:.4f} ms", f"{s['speedup_x']:.2f}× vs baseline", delta_color="off")
    r = st.columns(4)
    r[0].metric("PyTorch reference", f"{s['torch_ms']:.4f} ms" if s.get("torch_ms") else "n/a", help="PyTorch float32 implementation of this op on the same device.")
    r[1].metric("Best vs PyTorch", f"{s['speedup_vs_torch_x']:.2f}×" if s.get("speedup_vs_torch_x") else "n/a", help="Speedup of the best kernel over PyTorch (>1 = faster).")
    r[2].metric("Compiled / ran OK", f"{s.get('compile_rate_pct', 0):.0f}%", help="Share of generated kernels that compiled (reliability).")
    bt = s.get("best_throughput")
    r[3].metric("Best throughput", f"{bt['value']:.1f} {bt['unit']}" if bt else "n/a")
    for n in run.get("notes", []):
        st.caption("ℹ️ " + n)

    st.subheader("Results")
    st.plotly_chart(runtime_chart(attempts, dark), width="stretch", theme=None, config={"displaylogo": False}, key=f"{key}_chart")
    show_table(attempts)

    st.subheader("Inspect a kernel")
    ids = [a["id"] for a in attempts]
    pick = st.selectbox("Kernel", ids, index=ids.index(run["best_id"]), key=f"{key}_pick",
                        format_func=lambda i: f"{i} · {next(a for a in attempts if a['id'] == i).get('strategy', '')[:50]}")
    a = next(x for x in attempts if x["id"] == pick)
    st.markdown(f"**{reason_text(a['reason'])}** — {a.get('explanation', '')}")
    if a.get("hypothesis"):
        st.caption(f"Hypothesis: {a['hypothesis']}")
    t1, t2 = st.tabs(["Source", "Correctness tests"])
    with t1:
        st.code(a.get("code") or "(no source)", language="cpp" if cfg["backend"] == "cuda" else "python")
        st.caption(f"launch: block={a.get('block')}  ept={a.get('ept')}  warps={a.get('warps')}")
        if a.get("compile_error"):
            st.error(a["compile_error"])
        if run["best_id"] == a["id"] and a.get("code"):
            ext = "cu" if cfg["backend"] == "cuda" else "py"
            st.download_button("Download this kernel", a["code"], f"{cfg['op_key']}_{a['id']}.{ext}", key=f"{key}_dl")
    with t2:
        if a.get("cases"):
            df = pd.DataFrame(a["cases"]).rename(columns={"case": "Test case", "ok": "Pass", "max_abs_err": "Max abs err", "note": "Note"})
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.info("This kernel was not validated (it did not compile or was not generated).")


def render_recorded_history(path, dark: bool):
    """Read-only view of the earlier Tesla T4 / Triton experiment records (no values invented for missing generations)."""
    import json
    st.subheader("Recorded Tesla T4 / Triton experiments")
    st.caption("Earlier results recorded before this agent; shown for reference. Generations 14-33 have no individual records.")
    try:
        h = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        st.info(f"No recorded history found ({e}).")
        return
    df = pd.DataFrame(h["generations"])
    b = h["baseline"]
    c = st.columns(4)
    c[0].metric("Attempts", len(df))
    c[1].metric("Correct", int((df.correctness == "Passed").sum()))
    c[2].metric("Failed", int((df.correctness == "Failed").sum()))
    c[3].metric("Baseline", f"{b['execution_time_ms']:.5f} ms", f"block {b['block_size']} / {b['num_warps']} warps", delta_color="off")
    t = df.dropna(subset=["execution_time_ms"])
    fig = go.Figure(go.Scatter(x=t.generation, y=t.execution_time_ms, mode="markers", marker=dict(size=10, color="#fbb315")))
    fig.add_hline(y=b["execution_time_ms"], line_dash="dash", line_color="#257de0", annotation_text="Baseline Triton (best)")
    fig.update_layout(height=320, margin=dict(l=8, r=8, t=30, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis_title="Generation", yaxis_title="Execution time (ms)")
    st.plotly_chart(fig, width="stretch", theme=None, key="t4_chart")
    st.dataframe(df[["generation", "block_size", "num_warps", "correctness", "execution_time_ms", "improvement_pct", "failure_reason"]],
                 hide_index=True, width="stretch")
