"""Shared presentation of recorded experiments. No estimator calls."""
from functools import wraps
from numbers import Real
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import streamlit as st
from demo.services import analytics as a, results as r

TEAL, BLUE, PURPLE = "#2DD4BF", "#60A5FA", "#C084FC"
NA = "Unavailable"


def page(title, subtitle, color=TEAL):
    def decorate(fn):
        @wraps(fn)
        def render():
            css = (r.ROOT/"demo/assets/analytics.css").read_text()
            st.html(f"<style>{css} .st-key-analytics{{--accent:{color}}}</style>")
            with st.container(key="analytics"):
                st.title(title,anchor=False)
                st.caption(subtitle)
                try:
                    fn()
                except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError,StopIteration):
                    st.warning("Results unavailable. Check the saved data and experiment files for this selection.")
        return render
    return decorate


def records(task):
    data, missing = a.experiments(task)
    if missing:
        st.warning("Missing or malformed historical records · "+", ".join(missing))
    return data


def select(label, choices, key):
    return st.selectbox(label,list(choices),format_func=choices.get,key=key)


def label(key):
    return a.NAMES.get(key,key.replace("_"," "))


def cards(data, key="main"):
    with st.container(key="kpi_"+key):
        for col,(name,v) in zip(st.columns(len(data)),data.items()):
            if v is None or pd.isna(v):
                v = NA
            elif isinstance(v,int):
                v=f"{v:,}"
            elif isinstance(v,Real):
                v=f"{v:.4f}"
            col.metric(label(name),v)


def table(data):
    df = pd.DataFrame(data).rename(columns=label)
    if df.empty:
        st.info("No rows recorded for this selection.")
        return
    st.dataframe(df,hide_index=True,width="stretch")
    if df.isna().any().any():
        st.caption("Missing values indicate measures that were unavailable or did not apply.")


def image(path, caption):
    try:
        with Image.open(path) as im:
            im.verify()
        st.image(str(path),caption=caption,width="stretch")
    except (OSError,ValueError,SyntaxError):
        st.info("Figure unavailable · "+caption)


def chart(fig, title, height=275):
    fig.update_layout(template="plotly_dark",paper_bgcolor="#162236",plot_bgcolor="#162236",
                      font=dict(color="#CBD5E1",size=12),height=height,
                      title=dict(text=title,x=.04,font=dict(size=15,color="#F8FAFC")),
                      margin=dict(l=16,r=18,b=16,t=54),bargap=.35,
                      legend=dict(orientation="h",y=-.15))
    fig.update_xaxes(automargin=True,gridcolor="#29394F")
    fig.update_yaxes(automargin=True,gridcolor="#29394F")
    st.plotly_chart(fig,theme=None,use_container_width=True,config={"displayModeBar":False})


def bars(names, values, title, color=TEAL):
    pairs = [(str(n),float(v)) for n,v in zip(names,values) if pd.notna(v)]
    if not pairs:
        st.info(f"{title} unavailable.")
        return
    labels,nums=zip(*pairs)
    fig=go.Figure(go.Bar(y=list(labels),x=list(nums),orientation="h",marker_color=color,
                         texttemplate="%{x:,.5~f}",textposition="auto",hovertemplate="%{y} · %{x}<extra></extra>"))
    fig.update_yaxes(type="category",autorange="reversed")
    chart(fig,title,max(212,95+len(nums)*37))


def compare(df, fields, color=TEAL, key="score", dimension="Model"):
    if df.empty:
        st.info("Results unavailable for this protocol.")
        return
    options=[m for m in fields if m in df and df[m].notna().any()]
    if options:
        metric=st.selectbox("Metric",options,format_func=label,key=key)
        names=df[dimension].astype(str)
        if "Stage" in df:
            names=names+" · "+df.Stage
        bars(names,df[metric],label(metric),color)
    else:
        st.info("Metrics unavailable.")
    table(df)


def cv_table(versions):
    rows=[{"Stage":stage,"Metric":label(k),"Mean":v["mean"],"Std. dev.":v.get("std")}
          for stage,rec in versions.items() if rec for k,v in a.cv(rec).items()]
    if rows:
        table(rows)
    else:
        st.caption("No cross-validation scores recorded for this configuration.")


def parameters(record):
    info=a.search_info(record)
    cards({"Candidates":info["candidates"], "Combinations":info["total"],
           "Search":info["method"]},"search")
    criterion = {"neg_mean_absolute_error":"lowest mean absolute error",
                 "roc_auc":"highest ROC-AUC", "average_precision":"highest average precision"}
    st.write(f"**{info['strategy']}** · Selection by {criterion.get(info['criterion'], info['criterion'])}")
    if record.get("model_objective"):
        st.caption(f"Training objective · {record['model_objective']}")
    table(info["params"])
    if info["method"]=="RandomizedSearchCV":
        st.caption("Candidates count sampled configurations. Combinations count the full search space.")


def cluster_protocol(report):
    p=report["protocol"]
    st.caption(f"Separate tuning and reporting samples of {p['reporting_rows']:,} bookings. "
               f"K-Means and DBSCAN fit {p['data_rows']:,} rows. Agglomerative fits {p['subset_rows']:,}. "
               "DBSCAN excludes noise from scores. Full-fit Davies–Bouldin is a separate diagnostic.")


def cluster_search(algo):
    df=a.trials(algo)
    selected=df[df.selected]
    space={"kmeans":["n_clusters"],"agglomerative":["linkage","n_clusters"],
           "dbscan":["eps","min_samples"]}[algo]
    score="selection_score" if algo=="dbscan" else "silhouette"
    st.write(f"**Grid search · {len(df)} candidates** · Highest eligible {label(score)} on the tuning sample")
    if algo=="dbscan":
        st.caption("The selection score penalizes noise, cluster dominance and very small groups.")
    table([{"Parameter":label(k),"Search space":", ".join(map(str,sorted(df[k].unique()))),
            "Selected":str(selected[k].item())} for k in space])
    st.write(f"Selected tuning score · {selected[score].item():.4f}")
    image(r.CLUSTERS/f"search_{algo}.png","Historical parameter search")
    with st.expander("All candidate results"):
        table(df)


def historical_versions(data):
    from importlib.metadata import version
    recorded = data.get("hist_gradient_boosting_tuning",{}).get("sklearn_version")
    if recorded:
        st.caption(f"Historical HistGradientBoosting used scikit-learn {recorded}. The local runtime uses "
                   f"{version('scikit-learn')}. Artifact checks verify inference consistency. Historical scores have not been independently reproduced.")


def number(v):
    return f"{v:.4f}" if isinstance(v,Real) and pd.notna(v) else NA
