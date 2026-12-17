import streamlit as st
from demo.components import analytics as ui
from demo.services import analytics as a, results as r


@ui.page("Hyperparameters","Saved search results · No search is run or independently reproduced here.")
def render():
    task=st.radio("Task",["Regression","Classification","Clustering"],horizontal=True,key="search_task")
    if task=="Clustering":
        algo=ui.select("Algorithm",a.CLUSTER,"search_algo")
        report=r.read(r.CLUSTERS/"results.json")
        ui.cluster_protocol(report)
        ui.table(a.clusters(report,algo))
        ui.cluster_search(algo)
        return
    reg=task=="Regression"
    choices={k:a.REG[k] for k in ("rf","xgb","hist")} if reg else {k:a.CLS[k] for k in ("dt","mlp","hgb")}
    mid=ui.select("Model",choices,"search_model")
    records=ui.records(task.lower())
    versions=a.pair(mid,records)
    if not versions.get("Tuned"):
        st.warning("Tuning record unavailable.")
        return
    if mid=="xgb":
        st.info("The archived run reports grouped CV. The original repository’s uncommitted tuning script "
                "omitted the splitter argument during the audit. Rerunning that copy could change the folds.")
    ui.parameters(versions["Tuned"])
    st.subheader("Recorded training cross-validation",anchor=False)
    ui.cv_table(versions)
    protocol="validation_metrics" if reg else "validation" if mid=="hgb" else "test"
    st.subheader("Baseline vs tuned · "+("test" if protocol=="test" else "validation"),anchor=False)
    ui.compare(a.comparison(records,[mid],protocol),a.ERRORS if reg else a.SCORES,
               ui.TEAL if reg else ui.BLUE)
    top=versions["Tuned"].get("search",{}).get("top_five_candidates_by_cv_MAE")
    if top:
        with st.expander("Top five candidates by cross-validation MAE"):
            st.json(top)
