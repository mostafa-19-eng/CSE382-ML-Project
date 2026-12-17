import streamlit as st
from demo.components import analytics as ui
from demo.services import analytics as a, results as r


@ui.page("Clustering","Customer segments · Only K-Means can assign a new booking in Live Prediction. Official selection is pending.",ui.PURPLE)
def render():
    algo=ui.select("Algorithm",a.CLUSTER,"algorithm")
    variant=st.radio("Configuration",["Optimized","Baseline"],horizontal=True).lower()
    data=r.clustering()
    report=data["phase2"]
    row=next(v for v in report["comparison"] if v["algorithm"]==algo and v["variant"]==variant)
    fields=["n_clusters","silhouette","davies_bouldin","fit_time_s"]
    if algo=="dbscan":
        fields.append("noise_pct")
    ui.cards({k:row.get(k) for k in fields})
    ui.cluster_protocol(report)
    st.write(" · ".join(f"**{k}** {v}" for k,v in row["params"].items()))
    profiles=data["profiles"]
    profiles=profiles[(profiles.algorithm==algo)&(profiles.variant==variant)].drop(columns=["algorithm","variant"])
    counts=data["assignments"][algo+"_"+variant].dropna().astype(int).value_counts().sort_index()
    if counts.to_dict()!=dict(zip(profiles.cluster,profiles.bookings)):
        st.warning("Saved assignments disagree with profile counts. Check the clustering exports.")
        return
    names={i:"Noise" if i==-1 else f"Cluster {i}" for i in counts.index}
    ui.bars(names.values(),counts.values,"Bookings per segment",ui.PURPLE)
    label=ui.select("Inspect segment",names,"segment_"+algo+variant)
    p=profiles[profiles.cluster==label].iloc[0]
    if label==-1:
        st.write("DBSCAN marked these bookings as noise. They are excluded from separation scores.")
    st.write(f"**{p.share_pct:.1f}% of fitted bookings** · Median lead time {p.median_lead_days:g} days · "
             f"Mean stay {p.mean_nights:.2f} nights · {p.repeat_guest_pct:.1f}% repeat guests. "
             f"Most frequent market and customer type are {p.top_market_segment} and {p.top_customer_type}.")
    ui.table(profiles)
    with st.expander("PCA projection and fit details"):
        ui.image(r.CLUSTERS/f"pca_{algo}_{variant}.png",
                 f"Shared projection sample · labels from the {row['train_rows']:,}-row fit")
        if algo=="dbscan":
            ui.image(r.CLUSTERS/f"pca_dbscan_{variant}_sample_fit.png",
                     "Visualization only · independent sample fit, excluded from numerical results")
        elif algo=="agglomerative":
            ui.image(r.CLUSTERS/"hierarchical_dendrogram.png","Ward dendrogram · sampled bookings")
    with st.expander("Baseline, optimized fit and search"):
        ui.table(a.clusters(report,algo))
        ui.cluster_search(algo)
        if algo=="kmeans":
            st.caption("Earlier K-Means baseline · cleaned data with duplicates, separate protocol")
            ui.table([data["phase1"]])
