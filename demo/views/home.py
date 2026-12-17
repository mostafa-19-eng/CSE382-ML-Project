import streamlit as st
from demo.navigation import SHORTCUTS, navigate
from demo.components.layout import HOTEL


def render():
    with st.container(key="welcome"):
        st.html(f"""
        <div class="hero">
          {HOTEL}
          <div class="eyebrow">WELCOME TO</div>
          <h1>Hotel<span>IQ</span></h1>
          <div class="subtitle">Hotel Intelligence System</div>
          <p>Explore hotel booking data, predict room prices, assess cancellation risk, and discover customer segments.</p>
        </div>""")
        shortcuts = list(SHORTCUTS.items())
        for i in (0, 2):
            for col, (label, (page, focus, icon)) in zip(st.columns(2), shortcuts[i:i+2]):
                col.button(label, key=f"shortcut_{focus or 'data'}", icon=f":material/{icon}:",
                           width="stretch", on_click=navigate, args=(page, focus))
        st.html('<footer class="credit">CSE382 — Machine Learning · 2026</footer>')
