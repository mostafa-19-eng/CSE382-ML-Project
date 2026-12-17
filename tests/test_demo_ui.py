"""Exercise the actual Streamlit shell without fitting or altering local artifacts."""
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from demo.navigation import PAGES, SHORTCUTS

APP = Path(__file__).resolve().parents[1] / "app.py"


def start():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    return app


def test_minimal_landing(monkeypatch):
    from sklearn.pipeline import Pipeline
    from demo.services import artifacts
    def forbidden(*args, **kwargs):
        pytest.fail("Home should not load or train models")
    monkeypatch.setattr(Pipeline,"fit",forbidden)
    monkeypatch.setattr(artifacts,"load",forbidden)
    app = start()
    assert app.session_state.page == "Home"
    assert [b.label for b in app.sidebar.button] == list(PAGES)
    assert [b.label for b in app.main.button] == list(SHORTCUTS)
    assert not app.metric and not app.dataframe and not app.get("plotly_chart")
    markup = " ".join(e.proto.body for e in app.get("html"))
    assert "WELCOME TO" in markup and "Hotel Intelligence System" in markup
    assert "CSE382 — Machine Learning · 2026" in markup
    assert "H2" not in markup and "Project Overview" not in markup


@pytest.mark.parametrize("label",list(SHORTCUTS))
def test_shortcuts(label):
    app = start()
    page, focus, _ = SHORTCUTS[label]
    app.session_state.booking = {"Adults":2}
    app.button(key=f"shortcut_{focus or 'data'}").click().run()
    assert not app.exception
    assert app.session_state.page == page and app.session_state.focus == focus
    assert app.title[0].value == page
    assert any("pending" in md.value for md in app.markdown)
    app.button(key="nav_home").click().run()
    assert app.session_state.booking == {"Adults":2}
    assert app.session_state.focus is None


def test_sidebar_roundtrip():
    app = start()
    for label, (module, _) in PAGES.items():
        app.button(key=f"nav_{module}").click().run()
        assert not app.exception, label
        assert app.session_state.page == label
        assert app.button(key=f"nav_{module}").proto.type == "primary"
        assert [b.label for b in app.sidebar.button] == list(PAGES)
        if module != "home":
            assert app.title[0].value == label
    assert any("Hybrid Residual" in md.value for md in app.markdown)
    assert not app.warning


def test_missing_artifact(monkeypatch):
    from demo.services import artifacts
    original = artifacts.load
    def missing(entry):
        if entry["id"] == "dt":
            raise artifacts.ArtifactError("Missing dt")
        return original(entry)
    monkeypatch.setattr(artifacts, "load", missing)
    app = start()
    app.button(key="nav_status").click().run()
    assert not app.exception
    assert any("unavailable" in msg.value for msg in app.warning)
    assert any("--task classification" in cmd.value for cmd in app.code)
    app.button(key="nav_home").click().run()
    assert app.session_state.page == "Home"
