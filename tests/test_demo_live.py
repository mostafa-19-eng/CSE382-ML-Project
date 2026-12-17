from dataclasses import asdict
from datetime import date
from unittest.mock import patch
import pytest
from sklearn.pipeline import Pipeline
from demo import inference
from demo.components.booking import INITIAL, LABELS
from demo.registry import defaults, registry
from demo.services import artifacts
from tests.test_demo_inference import BOOKING
from tests.test_demo_ui import start


def live():
    app = start().button(key="shortcut_regression").click().run()
    assert not app.exception
    return app


def loaded():
    return live().button(key="load_example").click().run()


def submit(app):
    app.button(key="analyze").click().run()
    assert not app.exception and not app.error
    return app.session_state.submitted["report"]


def markup(app):
    return " ".join(el.proto.body for el in app.get("html"))


def test_fields_defaults_and_example():
    a = live()
    widgets = [el for el in (*a.number_input,*a.date_input,*a.selectbox,*a.checkbox)
               if el.key.startswith("field_")]
    assert len(widgets) == 23
    assert {el.key[6:]:el.value for el in widgets} == INITIAL
    assert set(LABELS) == set(asdict(BOOKING))
    assert a.session_state.choices["compare"] is False
    for task, mid in defaults(registry()).items():
        select = a.selectbox(key="pick_"+task)
        assert select.value == mid
        assert len(select.options) == sum(e["task"]==task for e in registry().values())
    with patch.object(inference,"analyze_booking") as api:
        a.button(key="load_example").click().run()
        api.assert_not_called()
    assert a.session_state.booking == dict(asdict(BOOKING),ArrivalDate=date(2016,8,9))
    assert "BB" in a.selectbox(key="field_Meal").options
    assert "submitted" not in a.session_state


def test_full_workflow_and_direct_parity(monkeypatch):
    def fail(*args,**kwargs):
        pytest.fail("Model fitting is forbidden")
    monkeypatch.setattr(Pipeline,"fit",fail)
    a = loaded()
    with patch.object(inference,"analyze_booking",wraps=inference.analyze_booking) as api:
        a.toggle(key="pick_compare").set_value(True).run()
        report = submit(a)
        a.run()
        api.assert_called_once()
        snapshot = a.session_state.submitted["snapshot"]
        assert api.call_args.args == snapshot
    direct = inference.analyze_booking(*snapshot)
    assert report == direct
    price, risk, segment = report["tasks"].values()
    assert price["adr"] == pytest.approx(128.92,abs=.01)
    assert price["accommodation_cost"] == pytest.approx(386.76,abs=.01)
    assert risk["probability"] == pytest.approx(.5039,abs=.0001)
    assert segment["cluster"] == 0
    assert set(price["comparisons"]) == {"rf","hist","xgb","voting"}
    assert set(risk["comparisons"]) == {"dt","mlp"}
    html = markup(a)
    for row in [price,*price["comparisons"].values()]:
        assert f'{row["adr"]:.2f} ADR' in html
    for row in [risk,*risk["comparisons"].values()]:
        assert f'{row["probability"]:.2%}' in html
    assert 'Cluster 0' in html and "386.76" in html


@pytest.mark.parametrize("reg,clf,cluster",[
    ("rf","dt","dbscan"),("xgb","mlp","agglomerative"),("hist","hgb","kmeans"),("voting","dt","kmeans")])
def test_selection_and_navigation(reg,clf,cluster):
    a = loaded()
    chosen = dict(regression=reg,classification=clf,clustering=cluster)
    for task, mid in chosen.items():
        a.selectbox(key="pick_"+task).set_value(mid).run()
    report = submit(a)
    assert report["selected"] == chosen
    seg = report["tasks"]["clustering"]
    if cluster != "kmeans":
        assert seg["status"]=="analysis_only" and "cluster" not in seg
        assert "Historical analysis only" in markup(a)
    assert report["tasks"]["regression"]["status"] == report["tasks"]["classification"]["status"] == "ok"
    a.button(key="nav_home").click().run()
    a.button(key="shortcut_classification").click().run()
    assert a.session_state.submitted["report"] == report
    assert a.session_state.focus == "classification"
    assert a.number_input(key="field_ADR").value == 130.5
    a.selectbox(key="pick_regression").set_value("hybrid").run()
    assert "submitted" not in a.session_state


def test_stale_reset_and_missing_rate():
    a = loaded()
    submit(a)
    a.number_input(key="field_ADR").set_value(None).run()
    assert "submitted" not in a.session_state and "128.92 ADR" not in markup(a)
    r = submit(a)
    assert list(r["errors"]) == ["classification"]
    assert "known booked ADR" in markup(a)
    assert "Cluster 0" in markup(a) and "128.92 ADR" in markup(a)
    a.button(key="reset_booking").click().run()
    assert a.session_state.booking == INITIAL and "submitted" not in a.session_state
    assert not a.session_state.example_loaded
    assert submit(a)["tasks"]["regression"]["status"]=="invalid"
    a.button(key="load_example").click().run()
    assert "submitted" not in a.session_state


def test_extrapolation_and_invalid_guests():
    a = loaded()
    a.date_input(key="field_ArrivalDate").set_value(date(2026,8,9)).run()
    assert submit(a)["warnings"]
    assert any("extrapolate" in msg.value for msg in a.warning)
    for field in ("Adults","Children"):
        a.number_input(key="field_"+field).set_value(0).run()
    assert len(submit(a)["errors"])==3
    assert "At least one guest" in markup(a)


def test_missing_artifact(monkeypatch):
    original = artifacts.load
    def missing(entry):
        if entry["id"]=="hgb":
            raise artifacts.ArtifactError("Missing hgb")
        return original(entry)
    monkeypatch.setattr(artifacts,"load",missing)
    a=loaded()
    r=submit(a)
    assert r["tasks"]["classification"]["status"]=="unavailable"
    assert "Artifact unavailable" in markup(a)
    assert "Cluster 0" in markup(a)


def test_custom_comparisons_and_reset():
    a = loaded()
    a.toggle(key="pick_compare").set_value(True).run()
    a.multiselect(key="pick_more_regression").set_value(["rf"]).run()
    a.multiselect(key="pick_more_classification").set_value(["mlp"]).run()
    r = submit(a)
    assert list(r["tasks"]["regression"]["comparisons"]) == ["rf"]
    assert list(r["tasks"]["classification"]["comparisons"]) == ["mlp"]
    a.button(key="nav_regression").click().run()
    a.button(key="nav_live_prediction").click().run()
    assert a.session_state.submitted["report"] == r
    a.toggle(key="pick_compare").set_value(False).run()
    assert "submitted" not in a.session_state
    a.selectbox(key="pick_regression").set_value("rf").run()
    a.button(key="reset_booking").click().run()
    assert a.selectbox(key="pick_regression").value == "hybrid"
    assert not a.toggle(key="pick_compare").value
