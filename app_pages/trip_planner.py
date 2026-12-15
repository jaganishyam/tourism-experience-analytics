"""The brief's end output: enter your details, get a predicted visit mode and recommended attractions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODE_COLORS, VISIT_MODES
from ui import charts, data
from ui.theme import boarding_pass, explain, itinerary, page_header

data.require_outputs()
m, attr = data.master(), data.attractions()
rec = data.recommender()

page_header("Trip planner",
            "Tell us where you are travelling from and when. The app predicts who you are likely travelling with "
            "and builds a ranked list of attractions, each with the rating you would probably give it.")

who = st.radio("Traveller", ["New traveller", "Returning traveller (I have a user ID)"], horizontal=True)
returning = who.startswith("Returning")

user_id, loc = -1, None
if returning:
    multi = data.profiles().query("Visits >= 2").UserId
    c1, c2 = st.columns([1, 2])
    user_id = int(c1.number_input("User ID", min_value=int(m.UserId.min()), max_value=int(m.UserId.max()),
                                  value=int(multi.iloc[0]) if len(multi) else int(m.UserId.iloc[0]), step=1))
    loc = data.user_location(user_id)
    if loc is None:
        c2.warning("No visits found for this user ID. Try another ID or choose 'New traveller'.")
        st.stop()
    c2.markdown(f"**Home:** {loc['City']}, {loc['Country']} ({loc['Region']}, {loc['Continent']})")
else:
    loc = data.location_picker("tp")

c1, c2, c3 = st.columns(3)
month = c1.selectbox("Travel month", data.MONTHS, index=6)
year = c2.number_input("Travel year", min_value=int(m.VisitYear.min()), max_value=int(m.VisitYear.max()) + 3,
                       value=int(m.VisitYear.max()))
pref_mode = c3.selectbox("Who are you travelling with?", ["Let the model predict"] + VISIT_MODES)

c4, c5 = st.columns([2, 1])
types = sorted(attr.AttractionType.dropna().unique())
liked = c4.multiselect("Attraction types you enjoy (optional)", types)
k = c5.slider("Number of suggestions", 3, 10, 5)
planned = st.selectbox("Already planning to visit a specific attraction? (optional, sharpens the visit-mode prediction)",
                       ["No"] + sorted(attr.Attraction.dropna().unique()))

if st.button("Plan my trip", type="primary"):
    st.session_state["tp_go"] = True
if not st.session_state.get("tp_go"):
    st.info("Fill in your details and press **Plan my trip**.")
    st.stop()

month_no = data.MONTHS.index(month) + 1
visited_attr = attr[attr.Visits.fillna(0) > 0]

# ---------------- 1. predicted visit mode ----------------
if planned != "No":
    cand = attr.loc[attr.Attraction == planned, "AttractionId"].tolist()
    weights = None
    basis = f"for a visit to {planned}"
else:
    top = visited_attr.nlargest(10, "Visits")
    cand, weights = top.AttractionId.tolist(), top.Visits.to_numpy()
    basis = "across the ten most visited attractions"
proba = data.predict_mode(loc, cand, year, month_no, user_id=user_id, weights=weights)
pred_mode = proba.index[0]
use_mode = pred_mode if pref_mode == "Let the model predict" else pref_mode

note = (f"Predicted {basis}. " + (f"You chose {use_mode}, so recommendations use that." if pref_mode != "Let the model predict"
                                  else "Recommendations are tailored to this travel party."))
extra = [("From", f"{loc['City']}, {loc['Country']}"), ("Second most likely", f"{proba.index[1]} ({proba.iat[1]:.0%})"),
         ("Year", str(year))]
boarding_pass(pred_mode, MODE_COLORS[pred_mode], float(proba.iat[0]), loc["Country"], f"{month} {year}", note, extra)

fig = go.Figure(go.Bar(x=proba.values[::-1], y=proba.index[::-1], orientation="h",
                       marker_color=[MODE_COLORS[x] for x in proba.index[::-1]],
                       text=[f"{v:.0%}" for v in proba.values[::-1]], textposition="outside",
                       hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
fig.update_xaxes(tickformat=".0%", range=[0, max(0.05, proba.max() * 1.25)], title="Probability")
charts.show(fig, height=300, title="How likely is each travel party?")

# ---------------- 2. recommendations ----------------
st.markdown("## Your recommended attractions")
if returning:
    hist = m[m.UserId == user_id]
    recs = rec.recommend_for_user(user_id, k=k, method="hybrid", exclude_visited=True,
                                  alpha=tuple(data.metrics()["recommendation"]["hybrid_weights"]))
    if liked:  # nudge towards the types the traveller asked for, keep the ranking otherwise
        recs = rec.recommend_for_user(user_id, k=len(rec.items), method="hybrid", exclude_visited=True,
                                      alpha=tuple(data.metrics()["recommendation"]["hybrid_weights"]))
        recs["boost"] = recs.AttractionType.isin(liked).astype(float) * 0.25
        recs["rank_score"] = (recs.Score - recs.Score.min()) / (recs.Score.max() - recs.Score.min() + 1e-9) + recs.boost
        recs = recs.sort_values("rank_score", ascending=False).head(k)
    source = "travellers whose visit history overlaps with yours, plus attractions similar to the ones you rated highly"
else:
    recs, level, support = rec.recommend_for_profile(loc["Continent"], loc["Region"], loc["Country"], use_mode,
                                                     liked, k=k)
    source = f"{support:,} {use_mode.lower()} travellers from the same {level}" if "all" not in level else level

ratings = data.predict_ratings(loc, recs.AttractionId, year, month_no, use_mode, user_id=user_id)
recs = recs.assign(PredRating=ratings)
stops = []
for _, r in recs.iterrows():
    chips = [r.AttractionType]
    if liked and r.AttractionType in liked:
        chips.append("matches your interests")
    a_row = attr.set_index("AttractionId").loc[r.AttractionId]
    why = f"Rated {a_row.AvgRating:.2f} on average across {int(a_row.Visits):,} visits." if a_row.Visits > 0 else ""
    stops.append({"title": r.Attraction, "meta": f"{r.AttractionCity}, {r.AttractionAddress}", "why": " " + why,
                  "rating": float(r.PredRating), "chips": chips})
itinerary(stops)
explain(f"Attractions ranked for you, based on {source}. The expected rating comes from the regression model, "
        f"assuming a {use_mode.lower()} trip in {month}.",
        "Start with the top stops. An expected rating near or below 4 means the place suits this travel party less well "
        "than the alternatives.")

if returning:
    with st.expander(f"Your past visits ({len(hist)})"):
        st.dataframe(hist[["VisitDate", "Attraction", "AttractionType", "VisitMode", "Rating"]]
                     .sort_values("VisitDate", ascending=False), hide_index=True, width="stretch",
                     column_config={"VisitDate": st.column_config.DateColumn("Visit", format="MMM YYYY")})
    prof = data.profiles()
    seg = prof.loc[prof.UserId == user_id, "Segment"]
    if len(seg):
        st.markdown(f"**Your traveller segment:** {seg.iat[0]}")
