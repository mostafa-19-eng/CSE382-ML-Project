import plotly.graph_objects as go
import streamlit as st
from demo.components import analytics as ui
from demo.services import analytics as a, results as r


@ui.page("Classification","Cancellation risk · HistGradientBoosting is provisional. Official selection is pending.",ui.BLUE)
def render():
    data=ui.records("classification")
    mid=ui.select("Classifier",a.CLS,"classifier")
    versions=a.pair(mid,data)
    split="validation" if mid=="hgb" else "test"
    stage=st.radio("Configuration",list(versions),index=len(versions)-1,horizontal=True)
    rec=versions[stage]
    if not rec:
        st.info("Selected record unavailable.")
        return
    scores=rec[split]
    st.subheader(f"{stage} · {split.title()} results",anchor=False)
    ui.cards({k:scores.get(k) for k in a.SCORES[:4]})
    st.caption("Average precision is shown only where recorded. Test and validation estimates use different partitions.")
    if mid=="lr":
        st.write("Historical Logistic Regression · saved baseline notebook output")
    left,right=st.columns([1,2])
    with left:
        st.metric("ROC-AUC",ui.number(scores.get("roc_auc")))
        st.metric("PR-AUC (AP)",ui.number(scores.get("pr_auc")))
    with right:
        cm=scores.get("confusion_matrix")
        if cm:
            categories=["Kept","Canceled"]
            fig=go.Figure(go.Heatmap(z=[[cm["tn"],cm["fp"]],[cm["fn"],cm["tp"]]],
                         x=categories,y=categories,texttemplate="%{z:,}",showscale=False,
                         colorscale=[[0,"#243856"],[1,"#3676b8"]],xgap=4,ygap=4,
                         hovertemplate="Actual %{y} · Predicted %{x} · %{z}<extra></extra>"))
            fig.update_yaxes(autorange="reversed",title="Actual")
            fig.update_xaxes(title="Predicted")
            ui.chart(fig,"Confusion matrix")
        else:
            st.caption("Numeric matrix unavailable. See recorded figures below.")
    ui.table(a.comparison(data,[mid],split))
    with st.expander("Recorded curves and figures"):
        if mid=="hgb":
            ui.image(r.PHASE/"classification_hgb_curves.png","Tuned validation · confusion matrix, ROC and precision–recall")
            if stage=="Baseline":
                st.caption("No separate baseline curve recorded.")
        else:
            if mid=="lr":
                ui.image(r.OUT/"phase1/confusion_matrix_baseline.png","Historical confusion matrix")
                path=r.OUT/"phase1/roc_curve_baseline.png"
            else:
                path=r.PHASE/f"{mid}_roc_{stage.lower()}.png"
            ui.image(path,stage+" test ROC")
            st.caption("Precision–recall curve unavailable for this experiment.")
    with st.expander("Five-fold cross-validation and tuning"):
        ui.cv_table(versions)
        if versions.get("Tuned"):
            ui.parameters(versions["Tuned"])
        else:
            st.caption("Search and training time unavailable.")
