"""Render only values returned for the submitted snapshot."""
from html import escape
from math import isfinite
from numbers import Real
import streamlit as st
from .booking import TASKS, LABELS


# Descriptions of the archived optimized K-Means profiles.
CLUSTER_MEANINGS = {
    0: "Longer stays booked further in advance",
    1: "Short stays booked closer to arrival",
    2: "Short stays by returning guests, often through the corporate segment",
}


CLUSTER_TITLES = {
    0: "Advance-Planned Stays",
    1: "Short-Notice Stays",
    2: "Returning Corporate Guests",
}


def message(row):
    return {"analysis_only":"Historical analysis only. Select K-Means to assign a new booking.",
            "unavailable":"Artifact unavailable. Check System Status or choose another model.",
            "failed":"This pipeline failed. Check System Status and try another model."}.get(
                row["status"], row.get("error","Check the booking inputs."))


def historical_metric(metrics, key, label, decimals):
    value = metrics.get(key) if isinstance(metrics, dict) else None
    if isinstance(value, Real) and isfinite(value):
        return f"{label} · {value:.{decimals}f}"
    return ""


def card(task, row, focus):
    ev = row.get("evaluation", {})
    detail = metric = explanation = title = ""
    if row["status"] != "ok":
        value = {"invalid":"Check inputs","unavailable":"Unavailable","failed":"Failed",
                 "analysis_only":"Analysis only"}[row["status"]]
        detail = message(row)
    elif task == "regression":
        value = f"{row['adr']:.2f} ADR"
        detail = f"{row['nights']} nights · Estimated cost {row['accommodation_cost']:.2f}"
        if ev:
            metric = historical_metric(ev["validation"], "MAE", "Historical validation MAE", 2)
    elif task == "classification":
        value = "Canceled" if row["canceled"] else "Not canceled"
        detail = f"{row['probability']:.2%} cancellation probability"
        if ev:
            metric = historical_metric(ev["metrics"], "f1", f"Historical {ev['split']} F1", 3)
    else:
        value = f"Cluster {row['cluster']}"
        cluster_title = CLUSTER_TITLES.get(row["cluster"])
        if cluster_title:
            title = f"<div><b>{escape(cluster_title)}</b></div>"
        if "profile" in row:
            p = row["profile"]
            detail = f"{p['bookings']:,} bookings · {p['share_pct']:.1f}% of bookings"
            metric = f"Top market · {p['top_market_segment']}"
            meaning = CLUSTER_MEANINGS.get(row["cluster"])
            if meaning and row.get("interpretation"):
                explanation = (f'<div><b>Typical booking</b><br>{escape(meaning)}. '
                               f'{escape(row["interpretation"])}</div>')
    st.html(f'''<article class="prediction {task} {'focused' if task==focus else ''}">
        <header>{TASKS[task]}</header>{title}<strong>{escape(value)}</strong>
        <div>{escape(detail)}</div><small>{escape(row['display'])}</small>
        <small>{escape(metric)}</small>{explanation}</article>''')


def comparison(task, row):
    cells = []
    for r in (row, *row["comparisons"].values()):
        if r["status"] != "ok":
            text = escape(message(r))
        elif task == "regression":
            text = f"{r['adr']:.2f} ADR · {r['accommodation_cost']:.2f} stay"
        else:
            text = f"{r['probability']:.2%} · " + ("Canceled" if r["canceled"] else "Not canceled")
        cells.append(f'<div><span>{escape(r["display"])}</span><b>{text}</b></div>')
    st.html(f'<section class="compare {task}"><h4>{TASKS[task]}</h4>{"".join(cells)}</section>')


def render(report, focus):
    rows = report["tasks"]
    st.subheader("Booking results", anchor=False)
    for col, (task, row) in zip(st.columns(3),rows.items()):
        with col:
            card(task,row,focus)
    for warning in dict.fromkeys(report["warnings"]):
        if "unavailable (" not in warning:
            st.warning(warning)
    groups = [(task,row) for task,row in rows.items() if row["comparisons"]]
    if groups:
        st.subheader("Same-booking comparison", anchor=False)
        st.caption("These predictions describe this booking only. They do not rank overall model performance.")
        for col, (task,row) in zip(st.columns(len(groups)),groups):
            with col:
                comparison(task,row)
    with st.expander("Submitted booking"):
        st.table([{"Field":LABELS.get(k,k), "Value":str(v)} for k,v in report["booking"].items()])
    with st.expander("Historical evaluation"):
        st.caption("Recorded experiments use separate evaluation protocols. No scores were recalculated.")
        for task,row in rows.items():
            ev = row.get("evaluation")
            if not ev:
                continue
            st.write("**"+row["display"]+"**")
            if task == "regression":
                st.json({split:ev[split] for split in ("validation","final_test","final_test_overlap_free")})
            elif task == "classification":
                st.json({ev["split"]:ev["metrics"]})
            else:
                st.caption("Reporting samples exclude DBSCAN noise. Fit sizes vary by algorithm.")
                st.table([{k:r[k] for k in ("variant","train_rows","scored_rows","silhouette","davies_bouldin")}
                          for r in ev["variants"]])
    with st.expander("Artifact provenance"):
        for row in rows.values():
            for model in (row,*row["comparisons"].values()):
                if "provenance" in model:
                    p = model["provenance"]
                    st.write("**"+model["display"]+"**")
                    st.json({k:p[k] for k in ("partition","rows","created","sha256","versions")})
