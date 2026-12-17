from pathlib import Path
import streamlit as st


def apply():
    css = (Path(__file__).parent / "assets/styles.css").read_text()
    st.html(f"<style>{css}</style>")
