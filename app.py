"""Autonomous GPU Kernel Engineer — interactive agent.   Run:  streamlit run app.py"""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Autonomous GPU Kernel Engineer", page_icon=":material/memory:", layout="wide")

import ui  # noqa: E402
from agent import sandbox  # noqa: E402
from agent.engine import RunConfig, run_agent  # noqa: E402
from agent.generators import PROVIDERS, LLMGenerator, OfflineGenerator  # noqa: E402
from agent.ops import OPS, case_labels, reference_name  # noqa: E402
from agent.store import Store  # noqa: E402

DATA = Path(os.environ.get("KGA_DATA_DIR", Path(__file__).parent / "data"))
store = Store(DATA)


# @st.cache_resource(show_spinner="Detecting GPU…")
def detect_env() -> dict:
    return sandbox.probe()


env = detect_env()
dark = ui.is_dark()

# --------------------------------------------------------------------------------------------
# Sidebar: environment + agent settings
# --------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/memory: Autonomous GPU Kernel Engineer")
    has_triton = bool(env.get("triton") and env.get("torch_cuda"))
    has_cuda = bool(env.get("cuda"))
    if has_triton or has_cuda:
        st.success(f"GPU detected: {env.get('torch_device') or env.get('device')}", icon=":material/check_circle:")
    else:
        st.info("No usable GPU backend found, so the agent uses **CPU emulation** (NumPy kernels). For GPU kernels you need an NVIDIA GPU with "
                "PyTorch (CUDA) + `triton` for Triton kernels, or `cupy-cuda12x` for CUDA C kernels (e.g. Kaggle/Colab/WSL; Triton does not run on plain Windows).",
                icon=":material/info:")
    st.caption(f"PyTorch: {env.get('torch') or 'not installed (NumPy reference is used)'}  ·  Triton: {env.get('triton') or 'not installed'}")
    backends = (["triton"] if has_triton else []) + (["cuda"] if has_cuda else []) + ["cpu"]
    backend = st.radio("Execution backend", backends, key="backend",
                       format_func=lambda b: {"triton": "Triton GPU kernels (PyTorch)", "cuda": "CUDA C GPU kernels (CuPy + NVRTC)",
                                              "cpu": "CPU emulation (NumPy)"}[b])
    gen_mode = st.radio("Kernel generator", ["offline", "llm"], key="gen_mode",
                        format_func=lambda g: {"offline": "Offline strategy library (no API key)", "llm": "LLM agent (writes the kernels)"}[g])
    api_key, model, provider, base_url, temp = "", "", "openai", "", 0.7
    if gen_mode == "llm":
        plabel = st.selectbox("LLM provider", list(PROVIDERS), key="provider")
        provider, base_url, model_default, env_var = PROVIDERS[plabel]
        api_key = st.text_input(f"API key ({env_var})", value=os.environ.get(env_var, ""), type="password", key="api_key",
                                help="Kept in memory for this session only. You can also set it as an environment variable.")
        model = st.text_input("Model", value=model_default, key=f"model_{provider}_{plabel}")
        if provider == "openai":
            base_url = st.text_input("API base URL", value=base_url, key=f"base_{plabel}")
        temp = st.slider("Creativity (temperature)", 0.0, 1.5, 0.7, 0.1)
    with st.expander("Benchmark & acceptance settings"):
        threshold = st.number_input("Accept if faster by at least (%)", 0.0, 50.0, 1.0, 0.5)
        repeats = st.number_input("Timing repeats", 5, 500, 30, 5)
        budget = st.number_input("Time budget per kernel (s)", 1.0, 120.0, 5.0, 1.0)
        timeout = st.number_input("Timeout per kernel (s)", 20.0, 900.0, 180.0, 10.0)
        seed = st.number_input("Random seed", 0, 9999, 0)
        patience = st.number_input("Stop early after N kernels without improvement (0 = never)", 0, 60, 0)
        use_registry = st.checkbox("Start from the registry's best kernel", True,
                                   help="Re-benchmarks the best kernel saved from earlier runs and uses it as the bar to beat if it beats the baseline.")
    st.caption("Kernels are compiled and run in a separate process per candidate, with a timeout. "
               "Generated code runs on your machine; use a machine you trust.")

# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
st.title("Autonomous GPU Kernel Engineer")
st.caption("Pick an operation → tell the agent how many kernels to try → it writes them, checks correctness, "
           "benchmarks against the current best, and keeps only verified improvements.")
tab_run, tab_reg, tab_hist, tab_t4 = st.tabs([":material/play_arrow: Agent", ":material/inventory_2: Registry", ":material/history: Past runs", ":material/science: Recorded T4 history"])

with tab_run:
    st.subheader("1 · Choose an operation")
    op_key = st.selectbox("Operation", list(OPS), key="op", format_func=lambda k: OPS[k].title)
    op = OPS[op_key]
    c = st.columns([3, 2])
    c[0].markdown(f"{op.description}  \n`{op.formula}`")
    c[1].caption(f"Correctness reference: {reference_name()} (rtol={op.rtol:g}, atol={op.atol:g}).")

    st.subheader("2 · Configure the agent")
    cc = st.columns(2)
    n_kernels = cc[0].number_input("How many kernels should the agent generate?", 1, 60, 6, key="n_kernels")
    size = cc[1].number_input(op.size_label, 1, 1 << 27, int(op.default_size[backend]), key=f"size_{op_key}_{backend}")
    with st.expander("Test data the agent will generate for the correctness check"):
        st.write("Every candidate must pass **all** of these cases (random data, odd sizes, and a stress case):")
        st.write(", ".join(f"`{x}`" for x in case_labels(op, int(size))))

    run_clicked = st.button("Run agent", type="primary", icon=":material/rocket_launch:")
    area = st.container()

    if run_clicked:
        if gen_mode == "llm" and not api_key:
            st.error("Enter an API key in the sidebar for the chosen LLM provider, or switch to the offline strategy library.")
            st.stop()
        cfg = RunConfig(op_key, int(n_kernels), int(size), backend, int(repeats), float(budget), float(threshold),
                        int(seed), float(timeout), use_registry, generator=gen_mode, patience=int(patience))
        try:
            generator = (LLMGenerator(op, backend, api_key, model, provider=provider, base_url=base_url, temperature=temp) if gen_mode == "llm"
                         else OfflineGenerator(op, backend, int(seed)))
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not start the generator: {e}")
            st.stop()
        st.session_state.pop("last_run", None)
        with area:
            st.subheader("3 · Agent at work")
            bar = st.progress(0.0, text="Starting…")
            status = st.status("Running", expanded=True)
            table_ph, chart_ph = st.empty(), st.empty()
            total = cfg.n_kernels + 1
            for ev in run_agent(cfg, generator, store):
                t, run = ev["type"], ev["run"]
                done = sum(1 for a in run["attempts"] if a["id"] != "registry")
                if t == "start":
                    status.write(f"Operation **{op.title}** on **{backend}** · size {cfg.size:,} · {cfg.n_kernels} kernels")
                elif t == "generating":
                    bar.progress(min(done / total, 1.0), text=ev["label"])
                elif t == "generated":
                    cand = ev["candidate"]
                    status.write(f"✍️ **{cand['id']}** — {cand['strategy']} (block={cand['block']}, ept={cand['ept']}, warps={cand.get('warps')}) → compiling, validating, benchmarking…")
                elif t == "evaluated":
                    a = ev["attempt"]
                    status.write(f"{ui.reason_text(a['reason'])} **{a['id']}** — {a['explanation']}")
                    ui.show_table(run["attempts"], table_ph)
                    chart_ph.plotly_chart(ui.runtime_chart(run["attempts"], dark), width="stretch", theme=None,
                                          config={"displaylogo": False}, key=f"live_{len(run['attempts'])}")
                elif t == "abort":
                    status.update(label="Aborted", state="error")
                    st.error("; ".join(run["notes"]))
                    st.stop()
                elif t == "done":
                    bar.progress(1.0, text="Done")
                    status.update(label="Finished", state="complete", expanded=False)
                    st.session_state["last_run"] = run
            area.empty()

    if "last_run" in st.session_state:
        st.divider()
        st.subheader("Result")
        ui.render_result(st.session_state["last_run"], dark, key="cur")

with tab_reg:
    st.subheader("Best verified kernel per operation")
    reg = store.registry()
    if not reg:
        st.info("Nothing here yet. Run the agent; the best verified kernel for each operation and backend is saved here.")
    else:
        rows = []
        for k, e in reg.items():
            v = e["versions"][-1]
            rows.append({"Operation": OPS[e["op"]].title if e["op"] in OPS else e["op"], "Backend": e["backend"],
                         "Device": e.get("device"), "Version": v["version"], "Best (ms)": v["runtime_ms"],
                         "Speedup vs baseline": v["speedup_x"], "Strategy": v["strategy"], "Updated": v["timestamp"], "_k": k})
        df = pd.DataFrame(rows)
        st.dataframe(df.drop(columns="_k"), hide_index=True, width="stretch", column_config={
            "Best (ms)": st.column_config.NumberColumn(format="%.4f"),
            "Speedup vs baseline": st.column_config.NumberColumn(format="%.2f×")})
        sel = st.selectbox("Inspect", df["_k"], format_func=lambda k: f"{df.loc[df['_k'] == k, 'Operation'].iloc[0]} · {reg[k]['backend']}")
        e = reg[sel]
        st.dataframe(pd.DataFrame([{k: v for k, v in x.items() if k != "code"} for x in e["versions"]]), hide_index=True, width="stretch")
        st.code(e["versions"][-1]["code"], language="cpp" if e["backend"] == "cuda" else "python")
        if st.button("Delete this registry entry", key="del_reg"):
            import json
            r = store.registry()
            r.pop(sel, None)
            (DATA / "registry.json").write_text(json.dumps(r, indent=1))
            st.rerun()

with tab_hist:
    st.subheader("Past runs")
    runs = store.list_runs()
    if not runs:
        st.info("No saved runs yet.")
    else:
        df = pd.DataFrame(runs)
        st.dataframe(df, hide_index=True, width="stretch", column_config={"speedup_x": st.column_config.NumberColumn("Speedup", format="%.2f×")})
        rid = st.selectbox("Open a run", df["run_id"])
        ui.render_result(store.load_run(rid), dark, key="past")

with tab_t4:
    ui.render_recorded_history(Path(__file__).parent / "data" / "recorded_t4_history.json", dark)
