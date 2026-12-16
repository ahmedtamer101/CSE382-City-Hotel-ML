"""Streamlit entry point for the City Hotel ML application."""

import streamlit as st

from src.application.dashboard import run_dashboard


st.set_page_config(
    page_title="City Hotel Intelligence",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

run_dashboard()
