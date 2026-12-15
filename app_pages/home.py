import pandas as pd
import streamlit as st

from ui import data
from ui.theme import explain, hero

data.require_outputs()
m = data.master()
cont = m[m.UserContinent != "Unknown"].UserContinent.value_counts()

hero(
    lede="Visit records from travellers around the world, turned into rating predictions, "
         "travel-party predictions and personal attraction recommendations.",
    stats=[(len(m), "visits analysed"), (m.UserId.nunique(), "travellers"),
           (m.AttractionId.nunique(), "attractions"), (m.UserCountry.nunique(), "source countries")],
    origins=[f"From {c}" for c in cont.index[:3]],
)

st.write("")
left, right = st.columns([1.15, 1], gap="large")
with left:
    st.markdown("## What this app answers")
    st.markdown(
        "Tourism agencies want to know **who** is travelling, **how happy** they will be and **what to suggest next**. "
        "The project answers the three questions from the brief with three models:")
    st.markdown(
        "- **How will a traveller rate an attraction?** A regression model predicts the 1–5 rating from the "
        "traveller's location, the visit details and the attraction's track record.\n"
        "- **Who are they travelling with?** A classifier predicts the visit mode: Business, Couples, Family, "
        "Friends or Solo.\n"
        "- **Where should they go next?** A recommender ranks attractions using similar travellers' ratings "
        "(collaborative filtering), attraction features (content-based) and a blend of both (hybrid).")
    st.page_link("app_pages/trip_planner.py", label="Try it: plan a trip", icon=":material/flight_takeoff:")
with right:
    st.markdown("## Where each business need is covered")
    st.table(pd.DataFrame([
        ["Personalised recommendations", "Trip planner, Recommendations"],
        ["Tourism analytics (hotspots, trends)", "Exploratory analysis, SQL analysis"],
        ["Customer segmentation", "Visit mode prediction, Traveller segments"],
        ["Customer retention", "Recommendations, Insights and report"],
        ["Predict satisfaction", "Rating prediction"],
    ], columns=["Business use case", "Page"]).style.hide(axis="index"))

st.markdown("## How the project was built")
steps = pd.DataFrame([
    ["1", "Data preparation", "Cleaned and joined 9 tables; fixed duplicates, impossible values and messy city names"],
    ["2", "Exploratory analysis", "Distributions, correlations, relationships, plus chi-square and Kruskal-Wallis tests"],
    ["3", "Model building", "Train / validate / test split; 5 regressors and 5 classifiers compared against baselines"],
    ["4", "Recommendation", "Collaborative, content-based and hybrid recommenders scored with HitRate, MAP, NDCG and RMSE"],
    ["5", "Insights", "Segments, hotspots and actions for marketing, operations and retention"],
], columns=["Step", "Stage", "What happened"])
st.dataframe(steps, hide_index=True, width="stretch")
explain("The workflow follows the brief: cleaning → EDA → visualisation → model building → evaluation and insights.",
        "Each stage has its own page in the sidebar, so a reviewer can check the evidence behind every result.")
