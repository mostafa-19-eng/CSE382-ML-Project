from base64 import b64encode
import streamlit as st

SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none" stroke="#2DD4BF"
 stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
 <path d="M4 57h56M17 57V14h30v43M22 14V8h20v6M17 26H7v31m40-31h10v31M27 57V46h10v11"/>
 <path d="M24 22h2m5 0h2m5 0h2M24 30h2m5 0h2m5 0h2M24 38h2m5 0h2m5 0h2M12 34v2m0 6v2m40-10v2m0 6v2"/>
</svg>"""
HOTEL = '<img alt="" src="data:image/svg+xml;base64,' + b64encode(SVG.encode()).decode() + '">'


def brand():
    st.html(f'<div class="brand">{HOTEL}<div>Hotel<span>IQ</span></div></div>')


def heading(title, description):
    st.title(title, anchor=False)
    st.write(description)


def pending(title, description, phase=5):
    heading(title, description)
    with st.container(border=True):
        st.markdown(f"**Integration pending · P{phase}**")
        st.caption("The shared booking form and results will appear here." if phase == 4
                   else "This analysis will be available in a later release.")
