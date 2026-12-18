"""P6 acceptance checks against the local fitted bundles and archived evidence."""
from dataclasses import asdict, replace
from itertools import product
import json
import re
from math import isfinite
from pathlib import Path
from shutil import copy2

import pandas as pd
import pytest
from PIL import Image

from demo.artifact_builders.checks import training_frame
from demo.inference import BookingInput, analyze_booking
from demo.inference.booking import MONTHS, TEXT
from demo.services import analytics, artifacts, results, status
from tests.test_demo_analytics import change, page, plot, scores
from tests.test_demo_inference import BOOKING, COMPARE
from tests.test_demo_live import loaded, markup, submit
from tests.test_demo_ui import start

REGRESSION = ("hybrid", "voting", "xgb", "rf", "hist")
CLASSIFICATION = ("hgb", "dt", "mlp")
CLUSTERING = ("kmeans", "agglomerative", "dbscan")
COMBINATIONS = tuple(product(REGRESSION, CLASSIFICATION, CLUSTERING))
TASKS = ("regression", "classification", "clustering")

CONSTRUCTED = {
    "direct-family": replace(
        BOOKING, ArrivalDate="2017-05-12", LeadTime=22, StaysInWeekendNights=2,
        StaysInWeekNights=4, Adults=3, Children=0, Babies=1, ReservedRoomType="D",
        Meal="HB", Country="PRT", MarketSegment="Direct", DistributionChannel="Direct",
        Agent=0, ADR=165.75, RequiredCarParkingSpaces=1),
    "repeat-corporate": replace(
        BOOKING, ArrivalDate="2015-11-03", LeadTime=1, StaysInWeekNights=1,
        Adults=1, Children=0, ReservedRoomType="F", Meal="SC", Country="FRA",
        MarketSegment="Corporate", DistributionChannel="Corporate", Agent=0,
        IsRepeatedGuest=1, PreviousCancellations=2, PreviousBookingsNotCanceled=5,
        DepositType="Non Refund", ADR=69.50, TotalOfSpecialRequests=0),
    "outside-history": replace(
        BOOKING, ArrivalDate="2026-12-18", LeadTime=700, StaysInWeekNights=14,
        Children=0, Meal="BB", Country="GBR", ADR=950),
}


@pytest.fixture(scope="module")
def historical_segments():
    profiles = pd.read_csv(results.CLUSTERS / "cluster_profiles.csv")
    return set(profiles.query("algorithm == 'kmeans' and variant == 'optimized'").cluster)


@pytest.fixture(scope="module")
def development_bookings():
    shared = training_frame("final_bundle").index
    for name in CLASSIFICATION:
        shared = shared.intersection(training_frame(name).index)
    rows = results.dataset().loc[shared].drop(index=8107)
    filters = {
        "same-day": rows.LeadTime.eq(0) & rows.Adults.eq(1),
        "long-lead": rows.LeadTime.gt(270) & rows.StaysInWeekNights.ge(3),
        "returning": rows.IsRepeatedGuest.eq(1) & rows.PreviousBookingsNotCanceled.gt(1),
        "family": rows.Children.gt(0) & rows.Babies.gt(0),
    }
    bookings = {}
    for label, mask in filters.items():
        candidates = rows[mask & rows.ADR.gt(0)]
        assert not candidates.empty, label
        row = candidates.iloc[0]
        fields = {}
        for key in asdict(BOOKING):
            if key == "ArrivalDate":
                month = MONTHS.index(row.ArrivalDateMonth) + 1
                fields[key] = f"{row.ArrivalDateYear:04d}-{month:02d}-{row.ArrivalDateDayOfMonth:02d}"
            elif key in TEXT:
                fields[key] = row[key].strip()
            else:
                fields[key] = float(row[key]) if key == "ADR" else int(row[key])
        bookings[label] = (int(row.name), BookingInput(**fields))
    assert len({row_id for row_id, _ in bookings.values()}) == len(bookings)
    return bookings


def verify_predictions(report, booking, segments):
    price, risk, cluster = (report["tasks"][task] for task in TASKS)
    assert price["status"] == risk["status"] == "ok", report["errors"]
    assert isfinite(price["adr"]) and isfinite(price["accommodation_cost"])
    assert price["nights"] == booking.StaysInWeekendNights + booking.StaysInWeekNights
    assert price["accommodation_cost"] == pytest.approx(price["adr"] * price["nights"])
    assert isinstance(risk["canceled"], bool) and 0 <= risk["probability"] <= 1
    if cluster["model"] == "kmeans":
        assert cluster["status"] == "ok" and cluster["cluster"] in segments
    else:
        assert cluster["status"] == "analysis_only" and "cluster" not in cluster
        assert len(cluster["evaluation"]["variants"]) == 2
    assert not report["errors"]
    return {
        "selected": report["selected"], "adr": price["adr"],
        "cost": price["accommodation_cost"], "canceled": risk["canceled"],
        "cancellation_probability": risk["probability"],
        "cluster_status": cluster["status"], "cluster": cluster.get("cluster"),
    }


@pytest.mark.parametrize("reg,clf,cluster", COMBINATIONS)
def test_selection_matrix(reg, clf, cluster, historical_segments):
    selection = dict(zip(TASKS, (reg, clf, cluster)))
    out = analyze_booking(BOOKING, selection)
    assert out["selected"] == selection
    print("P6_MATRIX", json.dumps(verify_predictions(out, BOOKING, historical_segments)))


@pytest.mark.parametrize("label", ["same-day", "long-lead", "returning", "family", *CONSTRUCTED])
def test_diverse_bookings(label, development_bookings, historical_segments):
    row, booking = (None, CONSTRUCTED[label]) if label in CONSTRUCTED else development_bookings[label]
    report = analyze_booking(booking, comparison_options=COMPARE)
    result = verify_predictions(report, booking, historical_segments)
    for task in TASKS[:2]:
        assert set(report["tasks"][task]["comparisons"]) == set(COMPARE[task])
        for model in report["tasks"][task]["comparisons"].values():
            assert model["status"] == "ok", (label, model)
            if task == "regression":
                assert isfinite(model["adr"]) and isfinite(model["accommodation_cost"])
            else:
                assert 0 <= model["probability"] <= 1
    assert any("outside historical range" in w for w in report["warnings"]) == (label == "outside-history")
    print("P6_SCENARIO", json.dumps(dict(result, scenario=label, row=row, input=asdict(booking))))


@pytest.mark.parametrize("change_fields,states,message", [
    ({}, ("invalid", "invalid", "invalid"), "Enter ArrivalDate"),
    ({"LeadTime": None}, ("invalid", "invalid", "invalid"), "Enter LeadTime"),
    ({"Children": -1}, ("invalid", "invalid", "invalid"), "nonnegative whole number"),
    ({"Adults": 0, "Children": 0}, ("invalid", "invalid", "invalid"), "At least one guest"),
    ({"ArrivalDate": None}, ("invalid", "invalid", "invalid"), "Enter ArrivalDate"),
    ({"ArrivalDate": "2016-02-30"}, ("invalid", "invalid", "invalid"), "valid arrival date"),
    ({"Meal": "unlisted"}, ("invalid", "invalid", "invalid"), "Unsupported Meal"),
    ({"ADR": None}, ("ok", "invalid", "ok"), "known booked ADR"),
    ({"ADR": 0}, ("ok", "invalid", "ok"), "positive booked ADR"),
    ({"ADR": -30}, ("ok", "invalid", "ok"), "positive booked ADR"),
    ({"ADR": float("inf")}, ("ok", "invalid", "ok"), "positive booked ADR"),
    ({"LeadTime": 2**31}, ("invalid", "invalid", "invalid"), "nonnegative whole number"),
    ({"LeadTime": 1.5}, ("invalid", "invalid", "invalid"), "nonnegative whole number"),
    ({"DaysInWaitingList": -1}, ("ok", "invalid", "ok"), "nonnegative whole number"),
])
def test_validation_matrix(change_fields, states, message, monkeypatch):
    from demo import inference

    def classifier_must_not_run(*args):
        pytest.fail("An invalid booking reached the cancellation classifier")

    monkeypatch.setattr(inference, "_classification", classifier_must_not_run)
    booking = replace(BOOKING, **change_fields) if change_fields else BookingInput()
    report = analyze_booking(booking)
    assert tuple(report["tasks"][task]["status"] for task in TASKS) == states
    assert all(message in error for error in report["errors"].values())


@pytest.mark.parametrize("damage,reason", [
    ("missing", "hgb.joblib"), ("checksum", "checksum mismatch"),
    ("corrupt", "hgb unavailable"), ("manifest", "Expecting property name"),
    ("runtime", "incompatible runtime"), ("schema", "fitted schema mismatch"),
])
def test_isolated_artifact_failures(tmp_path, monkeypatch, damage, reason):
    real_load = artifacts.load
    source = artifacts.ROOT / "artifacts/classification"
    folder = tmp_path / "artifacts/classification"
    folder.mkdir(parents=True)
    data = tmp_path / artifacts.DATA
    data.parent.mkdir()
    copy2(artifacts.ROOT / artifacts.DATA, data)
    for output in ("classification_hgb_tuning.json",):
        # Historical provenance is checked independently of deserialization.
        dest = tmp_path / "outputs/phase2" / output
        dest.parent.mkdir(parents=True)
        copy2(results.PHASE / output, dest)
    bundle = folder / "hgb.joblib"
    manifest = folder / "manifest.json"
    info = json.loads((source / manifest.name).read_text(encoding="utf-8"))
    if damage in ("corrupt", "checksum"):
        bundle.write_bytes(b"Not a Joblib object.")
        if damage == "corrupt":
            info["files"][bundle.name] = artifacts.checksum(bundle)
    elif damage != "missing":
        copy2(source / bundle.name, bundle)
    if damage == "runtime":
        info["provenance"]["versions"]["scikit-learn"] = "0.0"
    elif damage == "schema":
        info["models"]["hgb"]["features"].reverse()
    manifest.write_text("{" if damage == "manifest" else json.dumps(info), encoding="utf-8")

    def isolated(entry):
        if entry["id"] != "hgb":
            return real_load(entry)
        with monkeypatch.context() as scoped:
            scoped.setattr(artifacts, "ROOT", tmp_path)
            return real_load(entry)

    monkeypatch.setattr(artifacts, "load", isolated)
    report = analyze_booking(BOOKING, comparison_options=COMPARE)
    assert report["tasks"]["classification"]["status"] == "unavailable"
    assert reason in report["errors"]["classification"]
    assert "--task classification" in report["errors"]["classification"]
    assert all(row["status"] == "ok" for row in report["tasks"]["classification"]["comparisons"].values())
    assert report["tasks"]["regression"]["status"] == report["tasks"]["clustering"]["status"] == "ok"
    model = status.system_status()["models"]["hgb"]
    assert model["availability"] == "analysis_only" and reason in model["warning"]
    assert status.system_status()["models"]["dt"]["availability"] == "ready"


def test_missing_dataset(monkeypatch):
    missing_path = artifacts.ROOT / artifacts.DATA
    stat = Path.stat

    def without_dataset(path, *args, **kwargs):
        if path == missing_path:
            raise FileNotFoundError(2, "Dataset missing", str(path))
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", without_dataset)
    report = analyze_booking(BOOKING)
    assert any("Historical dates unavailable" in warning for warning in report["warnings"])
    assert all(row["status"] == "unavailable" for row in report["tasks"].values())
    assert status.system_status()["datasets"]["phase2"] is False
    app = start().button(key="nav_dataset").click().run()
    assert not app.exception
    assert any("Check the saved data" in warning.value for warning in app.warning)


def test_missing_optional_historical_metrics_leave_live_results(monkeypatch):
    real_read = results.read

    def without_metrics(path):
        record = real_read(path)
        if path.name == "classification_hgb_tuning.json":
            record["validation"].pop("f1")
        if path.name == "hybrid_residual_model.json":
            record["validation_metrics"].pop("MAE")
        return record

    monkeypatch.setattr(results, "read", without_metrics)
    app = loaded()
    report = submit(app)
    assert all(row["status"] == "ok" for row in report["tasks"].values())
    assert "cancellation probability" in markup(app)
    assert "Estimated cost" in markup(app)
    assert "Historical validation F1" not in markup(app)
    assert "Historical validation MAE" not in markup(app)


@pytest.mark.parametrize("version", results.DATA)
def test_every_eda_distribution(version):
    app = page("dataset")
    change(app.selectbox(key="version"), version)
    file = results.ROOT / "data" / results.DATA[version]
    df = pd.read_csv(file, skipinitialspace=version == "raw")
    if version == "raw":
        df = df.replace(r"^\s*(?:NULL)?\s*$", float("nan"), regex=True)
    for field in app.selectbox[1].options:
        change(app.selectbox[1], field)
        trace = plot(app)
        if field in {"ADR", "LeadTime"}:
            assert sum(trace["y"]) == df[field].notna().sum()
        else:
            values = df[field].map({0: "Not canceled", 1: "Canceled"}) if field == "IsCanceled" else df[field].str.strip()
            top = values.fillna("Missing").value_counts().head(12)
            assert trace["y"] == top.index.tolist()
            assert trace["x"] == top.tolist()


@pytest.mark.parametrize("algo", analytics.CLUSTER)
def test_every_segment(algo):
    app = page("clustering")
    change(app.selectbox(key="algorithm"), algo)
    saved = pd.read_csv(results.CLUSTERS / "cluster_profiles.csv")
    for variant in ("Baseline", "Optimized"):
        change(app.radio[0], variant)
        block = saved[(saved.algorithm == algo) & (saved.variant == variant.lower())]
        for row in block.itertuples():
            change(app.selectbox[1], row.cluster)
            assert any(f"{row.share_pct:.1f}% of fitted bookings" in m.value for m in app.markdown)
            if row.cluster == -1:
                assert any("excluded from separation scores" in m.value for m in app.markdown)


def test_notebook_and_archived_figures():
    notebook = json.loads((results.ROOT / "notebooks/classification_baseline_personD.ipynb").read_text(encoding="utf-8"))
    saved = "\n".join("".join(o.get("text", [])) for c in notebook["cells"] for o in c.get("outputs", []))
    app = page("classification")
    change(app.selectbox(key="classifier"), "lr")
    accuracy = scores(app)["Accuracy"]
    assert re.search(rf"^Accuracy:\s+{re.escape(accuracy)}\b", saved, re.M)
    assert analytics.logistic()["cv_5fold_on_train"]["accuracy"]["mean"] > 0
    for name in results.figures():
        with Image.open(results.ROOT / Path(name)) as figure:
            assert figure.width > 0 and figure.height > 0
            figure.verify()


def compare_metrics(app, select_index, table_index):
    widget = app.selectbox[select_index]
    labels = {analytics.NAMES.get(key, key.replace("_", " ")): key
              for key in analytics.ERRORS + analytics.SCORES + analytics.INDEXES}
    for label in widget.options:
        change(app.selectbox[select_index], labels[label])
        table = app.dataframe[table_index].value
        assert plot(app)["x"] == table[label].dropna().tolist()


def test_regression_comparison_metrics():
    app = page("regression")
    for model in ("rf", "hist", "xgb"):
        change(app.selectbox(key="regressor"), model)
        compare_metrics(app, 1, 0)


@pytest.mark.parametrize("task", ["Regression", "Classification", "Clustering"])
def test_all_comparison_metrics(task):
    app = page("comparison")
    change(app.radio[0], task)
    selectors = analytics.CLUSTER if task == "Clustering" else app.selectbox[0].options
    for selection in selectors:
        change(app.selectbox[0], selection)
        compare_metrics(app, 1, 0)


@pytest.mark.parametrize("task", ["Regression", "Classification"])
def test_tuning_comparison_metrics(task):
    app = page("optimization")
    change(app.radio[0], task)
    for model in ("rf", "xgb", "hist") if task == "Regression" else ("dt", "mlp", "hgb"):
        change(app.selectbox(key="search_model"), model)
        compare_metrics(app, 1, 2)


def test_all_reduction_metrics():
    app = page("reductions")
    saved = {}
    for record in results.reductions().values():
        for run in record["results"]:
            variant = "original" if run["variant"] == "no_pca" else run["variant"]
            key = (run["classifier"].replace("_", " ").title(), analytics.REP[variant])
            saved.setdefault(key, run["validation"])
    for variant in analytics.REP:
        change(app.selectbox(key="representation"), variant)
        for score in analytics.SCORES:
            change(app.selectbox[1], score)
            for idx, classifier in enumerate(("Logistic Regression", "Random Forest")):
                trace = plot(app, idx)
                assert trace["x"] == [saved[(classifier, name)][score] for name in trace["y"]]


def test_system_status_flags_malformed_history_without_hiding_fitted_model(monkeypatch):
    real_read = results.read

    def malformed(path):
        if path.name == "classification_hgb_tuning.json":
            raise json.JSONDecodeError("Malformed HGB result", "{", 1)
        return real_read(path)

    monkeypatch.setattr(results, "read", malformed)
    models = status.system_status()["models"]
    assert not models["hgb"]["analysis_available"]
    assert models["hgb"]["availability"] == "ready"
    assert models["dt"]["analysis_available"]
    report = analyze_booking(BOOKING)
    assert report["tasks"]["classification"]["status"] == "ok"
    assert any("Historical evaluation unavailable" in warning for warning in report["warnings"])
    app = start().button(key="nav_status").click().run()
    assert not app.exception
    assert any("Historical results unavailable" in message.value for message in app.caption)


def test_clearing_rate_preserves_current_fitted_price_and_segment():
    app = loaded()
    initial = submit(app)
    app.number_input(key="field_ADR").set_value(None).run()
    assert "submitted" not in app.session_state
    assert "Booking results" not in [item.value for item in app.subheader]
    partial = submit(app)
    for task in ("regression", "clustering"):
        assert partial["tasks"][task] == initial["tasks"][task]
    assert list(partial["errors"]) == ["classification"]
    assert "Enter the known booked ADR" in markup(app)
    price = initial["tasks"]["regression"]["adr"]
    cluster = initial["tasks"]["clustering"]["cluster"]
    assert f"{price:.2f} ADR" in markup(app) and f"Cluster {cluster}" in markup(app)
    app.button(key="reset_booking").click().run()
    assert "submitted" not in app.session_state
    assert all(row["status"] == "invalid" for row in submit(app)["tasks"].values())
