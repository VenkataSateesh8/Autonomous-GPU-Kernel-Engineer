from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_select_operation_run_agent_and_see_best(tmp_path, monkeypatch):
    monkeypatch.setenv("KGA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]

    at.radio(key="backend").set_value("cpu").run()  # the app defaults to a GPU backend when one is detected
    at.selectbox(key="op").select("relu").run()
    at.number_input(key="n_kernels").set_value(4).run()
    at.number_input(key="size_relu_cpu").set_value(200000).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]

    run = at.session_state["last_run"]
    assert run["config"]["op_key"] == "relu" and len(run["attempts"]) == 5
    assert any("Best kernel" in s.value or "No generated kernel" in s.value for s in list(at.success) + list(at.warning))
    best = next(a for a in run["attempts"] if a["id"] == run["best_id"])
    assert best["correct"]
    assert (tmp_path / "registry.json").exists()


def test_llm_mode_requires_key(tmp_path, monkeypatch):
    monkeypatch.setenv("KGA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="gen_mode").set_value("llm").run()
    at.button[0].click().run()
    assert any("API key" in e.value for e in at.error)
