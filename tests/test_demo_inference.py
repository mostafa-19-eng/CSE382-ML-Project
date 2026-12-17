from dataclasses import replace
from datetime import date
import json
import numpy as np
import pandas as pd
import pytest
from demo.inference import BookingInput, analyze_booking, _classification
from demo.inference.booking import normalize, frame, calendar_features, MONTHS
from demo.registry import registry, defaults, CONFIG
from demo.services import results, artifacts
from demo.services.status import system_status

# Development row 8107, shared by all supervised training/development partitions.
BOOKING = BookingInput(ArrivalDate="2016-08-09", LeadTime=142, StaysInWeekendNights=0,
    StaysInWeekNights=3, Adults=2, Children=1, Babies=0, Meal="BB", Country="ESP",
    MarketSegment="Online TA", DistributionChannel="TA/TO", IsRepeatedGuest=0,
    PreviousCancellations=0, PreviousBookingsNotCanceled=0, ReservedRoomType="A",
    DepositType="No Deposit", Agent=9, Company=0, DaysInWaitingList=0,
    CustomerType="Transient", ADR=130.5, RequiredCarParkingSpaces=0, TotalOfSpecialRequests=1)
COMPARE = {"regression":["voting","rf","xgb","hist"], "classification":["dt","mlp"]}


def test_shared_development_booking():
    from demo.artifact_builders.checks import training_frame
    for name in ("final_bundle","dt","mlp","hgb"):
        assert 8107 in training_frame(name).index


def test_calendar_all_rows():
    d = results.dataset()
    for y,m,day,w in d[["ArrivalDateYear","ArrivalDateMonth","ArrivalDateDayOfMonth",
                         "ArrivalDateWeekNumber"]].itertuples(index=False,name=None):
        derived = calendar_features(date(y, MONTHS.index(m)+1, day))
        assert tuple(derived.values()) == (y,m,w,day)


@pytest.mark.parametrize("mid,count", [("hybrid",20),("rf",20),("xgb",19),("hist",20),
                                       ("voting",20),("dt",27),("mlp",27),("hgb",27),("kmeans",12)])
def test_feature_layout(mid,count):
    e = registry()[mid]
    model, meta, _ = artifacts.load(e)
    X = frame(*normalize(BOOKING),e,model,meta)
    expected = results.dataset().loc[[8107],X.columns].reset_index(drop=True)
    if mid == "kmeans":
        expected = expected.apply(lambda s:s.str.strip() if s.dtype=="object" else s)
    else:
        assert X.Meal.item() == "BB       "
    pd.testing.assert_frame_equal(X,expected)
    assert X.shape == (1,count)
    assert ("ADR" in X) == (count==27)
    assert ("Country" in X) == (count in (20,27))


def test_direct_predictions(monkeypatch):
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.ensemble import VotingRegressor
    from sklearn.cluster import KMeans
    def forbidden(*args,**kwargs):
        pytest.fail("Unexpected training")
    for cls in (GridSearchCV,RandomizedSearchCV,Pipeline,VotingRegressor,KMeans):
        monkeypatch.setattr(cls,"fit",forbidden)
    report = analyze_booking(BOOKING,comparison_options=COMPARE)
    json.dumps(report, allow_nan=False)
    assert not report["errors"] and not report["warnings"]
    assert report["booking"]["TotalGuests"] == 3
    entries = registry()
    reg, clf, seg = [report["tasks"][t] for t in ("regression","classification","clustering")]
    bundle, meta, _ = artifacts.load(entries["hybrid"])
    voter = bundle["voter"]
    raw = results.dataset().loc[[8107]]
    X = raw[meta["features"]]
    base = voter.predict(X)
    assert reg["comparisons"]["voting"]["adr"] == pytest.approx(base[0])
    for mid in ("rf","hist","xgb"):
        direct = voter.named_estimators_[entries[mid]["member"]].predict(X)[0]
        assert reg["comparisons"][mid]["adr"] == pytest.approx(direct)
    residual = bundle["residual"].predict(X.drop(columns="Country").assign(BasePrediction=base))
    assert reg["adr"] == pytest.approx((base+0.5*residual)[0])
    assert reg["accommodation_cost"] == pytest.approx(3*reg["adr"])
    for mid,row in dict(hgb=clf,**clf["comparisons"]).items():
        model, meta, _ = artifacts.load(entries[mid])
        X = raw[meta["features"]]
        assert row["canceled"] == bool(model.predict(X)[0])
        assert row["probability"] == pytest.approx(model.predict_proba(X)[0,1])
    km, meta, _ = artifacts.load(entries["kmeans"])
    X = raw[meta["features"]].apply(lambda s:s.str.strip() if s.dtype=="object" else s)
    assert seg["cluster"] == km.historical_labels_[km.predict(X)[0]]
    assert seg["profile"]["cluster"] == seg["cluster"] and seg["interpretation"]


def test_class_order():
    class Reversed:
        classes_ = np.array([1,0])
        def predict(self,X):
            return [1]
        def predict_proba(self,X):
            return np.array([[.8,.2]])
    assert _classification(Reversed(),None)["probability"] == .8


@pytest.mark.parametrize("mid",["agglomerative","dbscan"])
def test_analysis_only(mid):
    row = analyze_booking(BookingInput(),{"clustering":mid})["tasks"]["clustering"]
    assert row["status"] == "analysis_only" and "cluster" not in row
    assert len(row["evaluation"]["variants"]) == 2


@pytest.mark.parametrize("changes", [dict(Adults=-1),dict(Children=0,Adults=0),
    dict(ArrivalDate="2016-02-30"),dict(LeadTime=float("nan")),dict(LeadTime=1.4),
    dict(StaysInWeekNights=float("inf")),dict(Meal="UNKNOWN-MEAL"),dict(IsRepeatedGuest=2)])
def test_invalid(changes):
    r = analyze_booking(replace(BOOKING,**changes))
    assert len(r["errors"]) == 3


@pytest.mark.parametrize("adr",[None,-100,0,"NaN"])
def test_partial_rate(adr):
    r = analyze_booking(replace(BOOKING,ADR=adr))
    assert list(r["errors"]) == ["classification"]
    assert "ADR" in r["errors"]["classification"]
    assert r["tasks"]["regression"]["status"] == r["tasks"]["clustering"]["status"] == "ok"


def test_model_specific_fields():
    r = analyze_booking(replace(BOOKING,Country="invalid"), comparison_options={"regression":["xgb"]})
    assert r["tasks"]["regression"]["status"] == "invalid"
    assert r["tasks"]["regression"]["comparisons"]["xgb"]["status"] == "ok"
    assert r["tasks"]["clustering"]["status"] == "ok"
    assert analyze_booking(replace(BOOKING,ArrivalDate="2026-01-01"))["warnings"]


def test_registry(tmp_path):
    entries = registry()
    assert len(entries)==16
    assert defaults(entries)==dict(regression="hybrid",classification="hgb",clustering="kmeans")
    assert [k for k,v in entries.items() if v["selection"]=="official"]==["hybrid"]
    cfg = json.loads(CONFIG.read_text())
    cfg["official"]["classification"]="dt"
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(cfg))
    assert defaults(registry(path))["classification"]=="dt"
    status = system_status()["models"]
    assert sum(e["availability"]=="ready" for e in status.values())==11
    assert status["dbscan"]["availability"]=="analysis_only"


@pytest.mark.parametrize("problem",["missing","incompatible"])
def test_artifact_failure(monkeypatch,problem):
    old = artifacts.stamp
    if problem=="missing":
        def stamp(path):
            if path.name=="hgb.joblib":
                raise FileNotFoundError(path)
            return old(path)
        monkeypatch.setattr(artifacts,"stamp",stamp)
    else:
        original = artifacts.json.loads
        def altered(text,*args,**kwargs):
            info = original(text,*args,**kwargs)
            if isinstance(info,dict) and info.get("provenance",{}).get("task")=="classification":
                info["provenance"]["python"]="0"
            return info
        monkeypatch.setattr(artifacts.json,"loads",altered)
    report = analyze_booking(BOOKING)
    assert list(report["errors"])==["classification"]
    assert report["tasks"]["classification"]["status"]=="unavailable"
    assert "build_artifacts" in report["warnings"][0]


def test_historical_services():
    cls = results.supervised("classification")
    assert cls["classification_hgb_tuning"]["split"]=="validation"
    assert cls["classification_dt_tuning"]["split"]=="test"
    assert cls["classification_mlp_baseline"]["cv"]
    assert results.supervised("regression")["final_test_regression"]["split"]=="final_test"
    assert results.clustering()["phase2"]["protocol"]["noise_in_metrics"] is False
    assert len(results.optimization()["clustering"])==33
    assert results.statistics("raw")["missing"]["Company"]==75641
    assert results.statistics()["duplicates"]==0
    for entry in registry().values():
        assert results.evaluation(entry)["origin"]=="historical"


def test_ambiguous_labels():
    from types import SimpleNamespace
    from demo.inference.booking import category_map
    enc = SimpleNamespace(categories_=[["BB ", "BB   "]])
    group = SimpleNamespace(steps=[("encoder",enc)])
    pre = SimpleNamespace(named_transformers_={"cat":group},transformers=[("cat",group,["Meal"])])
    with pytest.raises(ValueError,match="Ambiguous"):
        category_map(pre)


def test_changed_history(monkeypatch):
    original = artifacts.digest
    def changed(path,revision):
        return "changed" if path.name=="classification_hgb_tuning.json" else original(path,revision)
    monkeypatch.setattr(artifacts,"digest",changed)
    report = analyze_booking(BOOKING)
    assert report["warnings"] and not report["errors"]
    assert report["tasks"]["classification"]["provenance"]["changed_sources"]


def test_malformed_schema(monkeypatch):
    original = artifacts.json.loads
    def malformed(text,*args,**kwargs):
        info = original(text,*args,**kwargs)
        if isinstance(info,dict) and info.get("provenance",{}).get("task")=="classification":
            del info["models"]["hgb"]["dtypes"]["Agent"]
        return info
    monkeypatch.setattr(artifacts.json,"loads",malformed)
    r = analyze_booking(BOOKING,comparison_options={"classification":["mlp"]})
    assert list(r["errors"]) == ["classification"]
    assert r["tasks"]["classification"]["comparisons"]["mlp"]["status"] == "ok"


def test_wrong_capabilities():
    r = analyze_booking(BOOKING,{"classification":"hybrid","clustering":"kmeans"},
                        {"clustering":["dbscan"]})
    assert r["tasks"]["classification"]["status"]=="invalid"
    assert r["tasks"]["clustering"]["status"]=="ok" and r["warnings"]
