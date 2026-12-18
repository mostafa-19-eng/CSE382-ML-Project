import streamlit as st
from demo.registry import registry
from demo.components import analytics as ui
from demo.services import analytics as a, results as r, artifacts


@ui.page("PCA & LDA","Historical validation · Logistic Regression and Random Forest classification",ui.BLUE)
def render():
    key=ui.select("Feature representation",a.REP,"representation")
    pca,df=a.reductions()
    subset=df[df.Representation==a.REP[key]]
    selected=pca["chosen_variance_target"]
    ui.cards({"Processed inputs":pca["input_features_after_preprocessing"],
              "Selected dimensions":int(subset.Features.iloc[0]),"Chosen PCA target":f"{selected:.0%}"})
    entry=registry()[key]
    if entry["artifact"]:
        try:
            artifacts.load(entry)
            st.caption("Fitted transformation available locally. These classifier combinations are historical experiments only.")
        except artifacts.ArtifactError:
            st.warning("Local transformer unavailable. Historical results remain accessible.")
    else:
        st.caption("Historical representation only. There is no standalone live transformer for this option.")
    metric=st.selectbox("Validation metric",a.SCORES,index=3,format_func=ui.label)
    # The PCA and LDA scripts share control conditions. Keep both runs in the table.
    summary=df.drop_duplicates(["Representation","Classifier"])
    for col,(classifier,block) in zip(st.columns(2),summary.groupby("Classifier")):
        with col:
            ui.bars(block.Representation,block[metric],classifier+" · "+ui.label(metric),
                    [ui.TEAL if n==a.REP[key] else ui.BLUE for n in block.Representation])
    st.subheader("Selected representation",anchor=False)
    ui.table(subset)
    st.caption("Both reports include original features and the chosen PCA control. Charts show the first recorded run for shared controls.")
    with st.expander("Explained variance and projections",expanded=key!="original"):
        ui.table([{"Variance target":k,"Components":v} for k,v in pca["components_needed_for_variance"].items()])
        st.caption("PCA thresholds are cumulative variance targets. LDA uses the single discriminant available for two classes.")
        for kind in (["lda","pca"] if key=="lda" else ["pca","lda"]):
            if kind=="lda":
                ui.image(r.PHASE/"lda_projection.png","LDA projection by cancellation status")
            else:
                ui.image(r.PHASE/"pca_explained_variance.png","Cumulative explained variance")
