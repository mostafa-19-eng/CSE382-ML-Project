"""Shared session routing. Keep the booking independent of transient widgets."""
from importlib import import_module
import streamlit as st

PAGES = {
    "Home": ("home", "home"),
    "Live Prediction": ("live_prediction", "bolt"),
    "Dataset & EDA": ("dataset", "database"),
    "Regression": ("regression", "trending_up"),
    "Classification": ("classification", "category"),
    "Clustering": ("clustering", "hub"),
    "PCA & LDA": ("reductions", "layers"),
    "Model Comparison": ("comparison", "compare_arrows"),
    "Hyperparameters": ("optimization", "tune"),
    "System Status": ("status", "monitor_heart"),
}
SHORTCUTS = {
    "Data Analysis": ("Dataset & EDA", None, "bar_chart"),
    "Price Prediction": ("Live Prediction", "regression", "sell"),
    "Cancellation Prediction": ("Live Prediction", "classification", "event_busy"),
    "Customer Segmentation": ("Live Prediction", "clustering", "groups"),
}


def navigate(page, focus=None):
    st.session_state.page = page
    st.session_state.focus = focus


def render():
    from demo.components.layout import brand
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("focus", None)
    st.session_state.setdefault("booking", {})
    page = st.session_state.page
    with st.sidebar:
        brand()
        for title, (module, icon) in PAGES.items():
            st.button(title, key=f"nav_{module}", icon=f":material/{icon}:",
                      type="primary" if page == title else "secondary",
                      width="stretch", on_click=navigate, args=(title,))
    import_module(f"demo.views.{PAGES[page][0]}").render()
