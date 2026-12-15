"""
Tourism Experience Analytics: Streamlit entry point.

    streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Tourism Experience Analytics", page_icon=":material/flight_takeoff:",
                   layout="wide", initial_sidebar_state="expanded")

from ui import charts  # noqa: E402,F401  (registers the Plotly template)
from ui.theme import inject_css, sidebar_brand  # noqa: E402

inject_css()
sidebar_brand()

pages = {
    "Start here": [
        st.Page("app_pages/home.py", title="Overview", icon=":material/travel_explore:", default=True),
        st.Page("app_pages/trip_planner.py", title="Trip planner", icon=":material/flight_takeoff:"),
    ],
    "Analysis": [
        st.Page("app_pages/data_prep.py", title="Data preparation", icon=":material/cleaning_services:"),
        st.Page("app_pages/eda.py", title="Exploratory analysis", icon=":material/insights:"),
        st.Page("app_pages/sql_lab.py", title="SQL analysis", icon=":material/database:"),
    ],
    "Models": [
        st.Page("app_pages/rating_model.py", title="Rating prediction", icon=":material/star_half:"),
        st.Page("app_pages/visit_mode_model.py", title="Visit mode prediction", icon=":material/groups:"),
        st.Page("app_pages/recommender_lab.py", title="Recommendations", icon=":material/recommend:"),
    ],
    "Business": [
        st.Page("app_pages/segments.py", title="Traveller segments", icon=":material/donut_small:"),
        st.Page("app_pages/insights.py", title="Insights and report", icon=":material/lightbulb:"),
    ],
}
st.navigation(pages).run()
