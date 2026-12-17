"""P5 reads saved reports and dataset values only."""
import json
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from tests.test_demo_ui import start
from demo.services import analytics as a, results as r
from demo.components import analytics as ui
from demo.inference import BookingInput


def page(name):
    return healthy(start().button(key="nav_"+name).click().run())


def healthy(app):
    assert not app.exception and not app.error
    assert not app.warning, [m.value for m in app.warning]
    assert not app.get("form") and not app.number_input
    assert not any("H2" in m.value for m in app.markdown)
    return app


def change(widget,value):
    return healthy(widget.set_value(value).run())


def scores(app):
    return {m.label:m.value for m in app.metric}


def plot(app,index=0):
    return json.loads(app.get("plotly_chart")[index].proto.spec)["data"][0]


@pytest.mark.parametrize("version", r.DATA)
def test_dataset(version):
    app=page("dataset")
    change(app.selectbox(key="version"),version)
    df=pd.read_csv(r.ROOT/"data"/r.DATA[version],skipinitialspace=version=="raw")
    if version=="raw":
        df=df.replace(r"^\s*(?:NULL)?\s*$",float("nan"),regex=True)
    assert [int(m.value.replace(",","")) for m in app.metric]==[
        len(df),len(df.columns),df.isna().sum().sum(),df.duplicated().sum()]
    assert sum(plot(app)["y"])==len(df)
    assert app.dataframe[0].value["Missing"].sum()==df.isna().sum().sum()
    assert len(app.dataframe[1].value)==20
    for field in ("IsCanceled","LeadTime","Meal"):
        change(app.selectbox[1],field)
        trace=plot(app)
        assert sum(trace["y" if field=="LeadTime" else "x"])==len(df)


@pytest.mark.parametrize("mid",a.REG)
def test_regression(mid):
    app=page("regression")
    change(app.selectbox[0],mid)
    record=list(a.pair(mid,a.experiments("regression")[0]).values())[-1]
    assert float(app.metric[0].value)==pytest.approx(record["validation_metrics"]["MAE"])
    if mid!="linear":
        final=json.loads((r.PHASE/"final_test_regression.json").read_text())
        name=a.registry()[mid]["final"]
        assert float(app.metric[4].value)==final["final_test_metrics"][name]["MAE"]
        assert any(final["final_test_overlap_free_metrics"][name]["MAE"] in t.value.get("MAE",pd.Series()).values for t in app.dataframe)
    if mid in ("rf","hist","xgb"):
        assert list(app.dataframe[0].value.Stage)==["Baseline","Tuned"]


@pytest.mark.parametrize("mid",a.CLS)
def test_classifiers(mid):
    app=page("classification")
    change(app.selectbox[0],mid)
    if mid=="lr":
        assert float(app.metric[0].value)==a.logistic()["test"]["accuracy"]
        assert app.metric[-1].value==ui.NA
        return
    for variant in ("Baseline","Tuned"):
        change(app.radio[0],variant)
        split="validation" if mid=="hgb" else "test"
        suffix="tuning" if variant=="Tuned" else "baseline"
        record=json.loads((r.PHASE/f"classification_{mid}_{suffix}.json").read_text())[split]
        assert scores(app)["F1"]==f'{record["f1"]:.4f}'
        assert plot(app)["z"][1][1]==record["confusion_matrix"]["tp"]
        assert split.title() in app.subheader[0].value


@pytest.mark.parametrize("algo",a.CLUSTER)
def test_clusters(algo):
    app=page("clustering")
    change(app.selectbox[0],algo)
    saved=pd.read_csv(r.CLUSTERS/"comparison.csv")
    labels=pd.read_csv(r.CLUSTERS/"cluster_assignments.csv")
    for stage in ("Baseline","Optimized"):
        change(app.radio[0],stage)
        record=saved[(saved.algorithm==algo)&(saved.variant==stage.lower())].iloc[0]
        assert abs(float(scores(app)["Silhouette"])-record.silhouette)<.000051
        assert plot(app)["x"]==labels[algo+"_"+stage.lower()].value_counts().sort_index().tolist()
        assert app.dataframe[0].value.bookings.sum()==record.train_rows


def test_representations():
    app=page("reductions")
    raw=r.reductions()
    for mid in a.REP:
        change(app.selectbox[0],mid)
        run=next(s for d in raw.values() for s in d["results"] if s["variant"]==mid)
        assert int(scores(app)["Selected dimensions"])==run["n_features_into_classifier"]
        assert set(app.dataframe[0].value.Classifier)=={"Logistic Regression","Random Forest"}
        assert len(app.get("plotly_chart"))==2


def test_protocols():
    app=page("comparison")
    for task in ("Regression","Classification","Clustering"):
        change(app.radio[0],task)
        for group in app.selectbox[0].options:
            if task=="Clustering":
                group=next(k for k,v in a.CLUSTER.items() if v==group)
            change(app.selectbox[0],group)
            df=app.dataframe[0].value
            if task=="Classification":
                assert not ({"MLP","HistGradientBoosting"}<=set(df.Model))
            assert not df.empty and len(app.get("plotly_chart"))==1
            trace=plot(app)
            assert trace["x"]==df[app.selectbox[1].options[0]].dropna().tolist()


@pytest.mark.parametrize("task",["Regression","Classification","Clustering"])
def test_search(task):
    app=page("optimization")
    change(app.radio[0],task)
    if task=="Clustering":
        for algo in a.CLUSTER:
            change(app.selectbox[0],algo)
            assert len(app.dataframe[-1].value)==len(a.trials(algo))
        return
    for mid in (("rf","hist","xgb") if task=="Regression" else ("hgb","dt","mlp")):
        change(app.selectbox[0],mid)
        rec=a.pair(mid,a.experiments(task.lower())[0])["Tuned"]
        search=rec.get("search",rec)
        assert app.dataframe[0].value.Selected.tolist()==[str(search["best_params"][key]) for key in search["search_space"]]
        assert int(scores(app)["Candidates"])==a.search_info(rec)["candidates"]
        if mid=="xgb":
            assert "splitter" in app.info[0].value


def test_no_training_and_navigation(monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail("Unexpected fit")
    for estimator in (Pipeline,RandomizedSearchCV,GridSearchCV):
        monkeypatch.setattr(estimator,"fit",forbidden)
    app=start().button(key="shortcut_regression").click().run()
    app.button(key="load_example").click().run()
    app.button(key="analyze").click().run()
    before=app.session_state.submitted
    assert isinstance(before["snapshot"][0],BookingInput)
    for name in ("dataset","regression","classification","clustering","reductions","comparison","optimization"):
        healthy(app.button(key="nav_"+name).click().run())
    app.button(key="nav_live_prediction").click().run()
    assert app.session_state.submitted==before


@pytest.mark.parametrize("damage",["missing","malformed","metric","figure"])
def test_missing_results(monkeypatch,damage):
    read=r.read
    def changed(path):
        if path.name=="classification_hgb_tuning.json":
            if damage=="missing":
                raise FileNotFoundError
            if damage=="malformed":
                return ["bad"]
            if damage=="metric":
                rec=read(path)
                del rec["validation"]["roc_auc"]
                return rec
        return read(path)
    monkeypatch.setattr(r,"read",changed)
    if damage=="figure":
        monkeypatch.setattr(ui.Image,"open",lambda *args: (_ for _ in ()).throw(FileNotFoundError()))
    app=start().button(key="nav_classification").click().run()
    assert not app.exception
    if damage=="metric":
        assert scores(app)["ROC-AUC"]==ui.NA
    elif damage=="figure":
        assert "unavailable" in app.info[0].value
    else:
        assert app.warning
