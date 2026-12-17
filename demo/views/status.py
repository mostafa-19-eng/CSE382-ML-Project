import streamlit as st
from demo.components.layout import heading
from demo.services.status import system_status


def render():
    heading("System Status", "Local datasets, fitted models and historical results")
    with st.spinner("Checking local files and model compatibility…"):
        status = system_status()
    datasets = {"raw": "Original bookings", "cleaned": "Cleaned bookings", "phase2": "Deduplicated bookings"}
    st.subheader("Datasets", anchor=False)
    for key, available in status["datasets"].items():
        st.write(f"{datasets[key]} · {'Available' if available else 'Missing'}")
    for task, title in (("regression", "Regression"), ("classification", "Classification"),
                        ("clustering", "Clustering"), ("transformations", "PCA & LDA")):
        st.subheader(title, anchor=False)
        with st.container(border=True):
            for model in status["models"].values():
                if model["task"] != task:
                    continue
                left, right = st.columns([2,1])
                left.write(model["display"])
                ready = model["availability"] == "ready"
                label = "Ready" if ready else "Analysis only" if model["analysis_available"] else "Unavailable"
                right.badge(label, color="green" if ready else "gray")
                if "warning" in model:
                    st.warning("Fitted artifact unavailable. Check the demo environment and local files.")
                    st.code(f"python -m scripts.verify_artifacts --task {task}", language="bash")
                if not model["analysis_available"]:
                    st.caption("Historical results unavailable.")
                if model.get("provenance", {}).get("changed_sources"):
                    st.warning("Historical files changed since artifact generation.")
