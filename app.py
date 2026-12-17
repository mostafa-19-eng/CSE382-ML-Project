"""HotelIQ local application entry point."""
import streamlit as st
from demo import navigation, theme

st.set_page_config(page_title="HotelIQ · Hotel Intelligence System", page_icon="🏨",
                   layout="wide", initial_sidebar_state="auto")
theme.apply()
navigation.render()
