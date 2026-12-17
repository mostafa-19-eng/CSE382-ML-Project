import numpy as np
import plotly.graph_objects as go
import streamlit as st
from demo.components import analytics as ui
from demo.services import results as r


@ui.page("Dataset & EDA","Explore booking patterns and trace how cleaning changes the sample.")
def render():
    version=ui.select("Dataset version",{"phase2":"Deduplicated","cleaned":"Cleaned","raw":"Original"},"version")
    df,stats=r.dataset(version),r.statistics(version)
    ui.cards({"Bookings":stats["rows"],"Variables":stats["columns"],
              "Missing values":sum(stats["missing"].values()),"Duplicate rows":stats["duplicates"]})
    feature=st.selectbox("Distribution",["ADR","LeadTime","IsCanceled","MarketSegment","CustomerType",
                                        "Meal","Country","DistributionChannel","DepositType","ReservedRoomType"])
    if feature in ("ADR","LeadTime"):
        counts,edges=np.histogram(df[feature].dropna(),bins=65)
        fig=go.Figure(go.Bar(x=((edges[:-1]+edges[1:])/2).tolist(),y=counts.tolist(),
                             marker_color=ui.TEAL,hovertemplate="Bin center %{x:.2f} · %{y:,} bookings<extra></extra>"))
        ui.chart(fig,"Bookings by "+("daily rate" if feature=="ADR" else "lead time in days"))
    else:
        values=df[feature].map({0:"Not canceled",1:"Canceled"}) if feature=="IsCanceled" else df[feature].str.strip()
        counts=values.fillna("Missing").value_counts()
        ui.bars(counts.index[:12],counts.values[:12],"Bookings by "+feature,ui.BLUE)
        if len(counts)>12:
            st.caption("Showing the 12 most frequent categories.")
    with st.expander("Variables, missing values and preview"):
        ui.table([{"Variable":c,"Storage type":str(df[c].dtype),"Missing":stats["missing"][c],
                   "Distinct":df[c].nunique()} for c in df])
        st.caption("First 20 bookings")
        ui.table(df.head(20))
    with st.expander("Cleaning and feature preparation"):
        st.write("Original data includes padded NULL markers and blanks. Cleaning removes reservation outcomes, "
                 "keeps positive rates up to 1,000 and excludes empty guest parties. Missing country becomes Unknown. "
                 "Missing children, agent and company become zero. The pipeline derives guest totals and room mismatch.")
        st.write("The cleaned version preserves exact repeats because group bookings can share details. "
                 "The deduplicated version keeps the first occurrence of each row for the later experiments.")
        st.write("Supervised pipelines impute, scale numeric inputs, encode categories and map month to sine and cosine. "
                 "Feature availability at booking creation remains pending team review for waiting time and requests.")
    with st.expander("Recorded exploration figures · original data"):
        for name,title in [("adr_distribution","Daily rates below 500"),("correlation_heatmap","Feature correlations"),
                           ("stratified_density_plots","Distributions by cancellation status")]:
            ui.image(r.OUT/f"{name}.png",title)
