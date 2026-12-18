import streamlit as st
from demo.components import analytics as ui
from demo.services import analytics as a, results as r


@ui.page("Model Comparison","Historical experiments only · Compare predictions for a single booking in Live Prediction.")
def render():
    task=st.radio("Task",["Regression","Classification","Clustering"],horizontal=True,key="compare_task")
    if task=="Clustering":
        report=r.clustering()["phase2"]
        ui.cluster_protocol(report)
        st.caption("Compare variants within each algorithm. Fitted subsets and noise handling differ across algorithms.")
        algo=ui.select("Algorithm",a.CLUSTER,"compare_algo")
        ui.compare(a.clusters(report,algo),a.INDEXES,ui.PURPLE,dimension="Algorithm")
        with st.expander("All fits and protocols"):
            ui.table(a.clusters(report))
            st.caption("Earlier cleaned-data experiment · separate sample and features")
            ui.table([r.read(r.OUT/"clustering/baseline_results.json")])
        return
    records=ui.records(task.lower())
    if task=="Regression":
        groups={
            "Validation · grouped split":(["rf","xgb","voting","hybrid"],"validation_metrics"),
            "Validation · historical gradient boosting":(["hist"],"validation_metrics"),
            "Validation · earlier cleaned data":(["linear"],"validation_metrics"),
            "Grouped cross-validation · tuned":(["rf","xgb"],"cv"),
            "Grouped cross-validation · historical gradient boosting":(["hist"],"cv"),
            "Validation · overlap-free":(["xgb","voting","hybrid"],"overlap"),
            "Final test · full holdout":([], "final"),
            "Final test · overlap-free":([], "final_overlap")}
        selection=st.selectbox("Evaluation protocol",list(groups))
        ids,protocol=groups[selection]
        st.caption("Hybrid Residual was selected before final testing. Final scores document the development refits.")
        if "overlap" in protocol:
            st.caption("Excludes rows matching earlier inputs after Country is removed.")
        df=a.comparison(records,ids,protocol) if ids else a.final(records,protocol=="final_overlap")
        ui.compare(df,a.ERRORS)
        ui.historical_versions(records)
    else:
        groups={"Test · Decision Tree and MLP":(["dt","mlp"],"test"),
                "Validation · HistGradientBoosting":(["hgb"],"validation"),
                "Historical test · Logistic Regression":(["lr"],"test"),
                "Training CV · Decision Tree and MLP":(["dt","mlp"],"cv"),
                "Training CV · HistGradientBoosting":(["hgb"],"cv"),
                "Historical training CV · Logistic Regression":(["lr"],"cv")}
        ids,protocol=groups[st.selectbox("Evaluation protocol",list(groups))]
        st.caption("Separate training partitions and selection criteria. Mean training CV, validation and test scores are kept apart.")
        ui.compare(a.comparison(records,ids,protocol),a.SCORES,ui.BLUE)
    st.caption("Times are in seconds. Search totals include multiple fits and are separate from individual fit times.")
