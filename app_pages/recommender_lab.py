import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import VISIT_MODES
from ui import charts, data
from ui.theme import explain, itinerary, page_header

data.require_outputs()
rec = data.recommender()
m, attr, prof = data.master(), data.attractions(), data.profiles()
rmet = data.metrics()["recommendation"]
alpha = tuple(rmet.get("hybrid_weights", (0.5, 0.3, 0.2)))

page_header("Recommendations",
            "Three ways to suggest attractions: from similar travellers' ratings (collaborative filtering), from the "
            "attraction's own features (content-based), and a blend of both with popularity (hybrid).")

METHODS = {"Hybrid": "hybrid", "Collaborative filtering": "collaborative", "Content-based": "content",
           "Popularity (baseline)": "popularity"}

t1, t2, t3, t4 = st.tabs(["Returning traveller", "New traveller", "Similar attractions", "How good are they?"])

with t1:
    c1, c2, c3 = st.columns([1, 1.4, 1])
    pool = prof.query("Visits >= 2").sort_values("Visits", ascending=False).UserId.head(500).tolist()
    uid = c1.selectbox("Traveller (user ID)", pool, help="Travellers with at least two visits")
    method = c2.radio("Approach", list(METHODS), horizontal=True)
    k = c3.slider("How many", 3, 10, 5, key="rl_k")
    hist = m[m.UserId == uid].sort_values("VisitDate")
    st.markdown(f"**Visited so far** ({hist.UserCountry.iat[0]}, segment: "
                f"{prof.loc[prof.UserId == uid, 'Segment'].iat[0] if 'Segment' in prof else '-'})")
    st.dataframe(hist[["VisitDate", "Attraction", "AttractionType", "VisitMode", "Rating"]], hide_index=True,
                 width="stretch", column_config={"VisitDate": st.column_config.DateColumn("Visit", format="MMM YYYY")})
    out = rec.recommend_for_user(uid, k=k, method=METHODS[method], alpha=alpha)
    itinerary([{"title": r.Attraction, "meta": f"{r.AttractionType}, {r.AttractionCity}",
                "why": f" Score {r.Score:.3f}. Visited {r.Visits:,} times.", "rating": float(r.ExpectedRating),
                "chips": []} for _, r in out.iterrows()])
    explain("Attractions this traveller has not visited yet, ranked by the chosen approach. Expected rating comes from "
            "item-based collaborative filtering.",
            "Switch approaches to see the difference: collaborative follows what similar travellers did, content-based "
            "stays close to the types and places this traveller already liked.")

with t2:
    loc = data.location_picker("rl")
    c1, c2, c3 = st.columns([1, 2, 1])
    mode = c1.selectbox("Travelling as", VISIT_MODES, index=1, key="rl_mode")
    liked = c2.multiselect("Attraction types you enjoy", sorted(attr.AttractionType.dropna().unique()), key="rl_types")
    k2 = c3.slider("How many", 3, 10, 5, key="rl_k2")
    out, level, support = rec.recommend_for_profile(loc["Continent"], loc["Region"], loc["Country"], mode, liked, k=k2)
    itinerary([{"title": r.Attraction, "meta": f"{r.AttractionType}, {r.AttractionCity}",
                "why": f" Visited {r.Visits:,} times.", "rating": None,
                "chips": ["matches your interests"] if r.TypeMatch else []} for _, r in out.iterrows()])
    explain(f"With no history, the recommender looks at what {mode.lower()} travellers from the same {level} rated highly "
            f"({support:,} visits), then adds your preferred types and overall popularity.",
            "This solves the cold-start problem: a first-time visitor still gets suggestions that fit their profile.")

with t3:
    a_name = st.selectbox("Attraction", attr.sort_values("Visits", ascending=False).Attraction)
    a_id = int(attr.loc[attr.Attraction == a_name, "AttractionId"].iat[0])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Similar by features")
        st.dataframe(rec.similar_attractions(a_id, 6, "content").drop(columns="AttractionId"), hide_index=True,
                     width="stretch")
    with c2:
        st.markdown("#### Often visited by the same travellers")
        st.dataframe(rec.similar_attractions(a_id, 6, "collaborative").drop(columns="AttractionId"), hide_index=True,
                     width="stretch")
    explain("Left: attractions with the same type, city or country and a similar popularity and rating profile. "
            "Right: attractions that share visitors with this one (co-visitation).",
            "Use the left list for 'more like this' and the right list for 'travellers who went here also went to'.")

    st.markdown("#### The user × attraction matrix behind collaborative filtering")
    sample_users = prof.query("Visits >= 3").UserId.head(40)
    mat = (m[m.UserId.isin(sample_users)].pivot_table(index="UserId", columns="Attraction", values="Rating", aggfunc="mean"))
    fig = px.imshow(mat, color_continuous_scale=charts.SEQUENTIAL, zmin=1, zmax=5, aspect="auto")
    fig.update_layout(xaxis_title="", yaxis_title="Traveller", coloraxis_colorbar_title="Rating", xaxis_tickangle=-45)
    charts.show(fig, height=520, title="Ratings by 40 frequent travellers (blank = not visited)")
    density = len(m.groupby(["UserId", "AttractionId"])) / (m.UserId.nunique() * m.AttractionId.nunique())
    explain(f"Each row is a traveller, each column an attraction. Across all travellers only {density:.1%} of the cells "
            "are filled.",
            "Collaborative filtering fills the blanks using travellers with overlapping rows. The sparser the matrix, "
            "the more the hybrid has to lean on content and popularity.")

with t4:
    k = rmet["k"]
    r = pd.DataFrame(rmet["ranking"])
    st.dataframe(r.style.format(precision=4).highlight_max(subset=[c for c in r.columns if c != "Approach"], color="#FCEFD2"),
                 hide_index=True, width="stretch")
    best_name = r.loc[r[f"MAP@{k}"].idxmax(), "Approach"]
    fig = go.Figure(go.Bar(x=r[f"HitRate@{k}"], y=r.Approach, orientation="h", text=r[f"HitRate@{k}"].map("{:.0%}".format),
                           marker_color=[charts.ACCENT if a == best_name else charts.SINGLE for a in r.Approach]))
    fig.update_layout(xaxis_tickformat=".0%", yaxis_autorange="reversed", xaxis_title=f"HitRate@{k}")
    charts.show(fig, height=300, title=f"How often the hidden visit is in the top {k}")
    random_hit = k / max(1, rmet["n_items"] - 1)
    explain(f"Leave-one-out test on {rmet['users_evaluated']:,} travellers: one real visit is hidden, the recommender "
            f"ranks every attraction the traveller has not visited, and we check where the hidden one lands. Picking at "
            f"random would hit about {random_hit:.0%} of the time.",
            f"{best_name} ranks best on MAP@{k}. The hybrid weights (collaborative, content, popularity) = {alpha} were "
            "tuned on a separate half of the travellers, so the scores shown are not tuned on the same people.")
    st.markdown("#### Rating prediction accuracy")
    rr = pd.DataFrame(rmet["rating"])
    st.dataframe(rr.style.format(precision=4).highlight_min(subset=["RMSE", "MAE"], color="#FCEFD2"),
                 hide_index=True, width="stretch")
    explain("RMSE and MAE of the rating each collaborative model predicts for the hidden visit, against a global-average "
            "baseline.", "Lower is better. This is the brief's RMSE check for the recommender.")
    with st.expander("What the metrics mean"):
        st.markdown(f"- **HitRate@{k}** (= Recall@{k} here, one hidden item): share of travellers whose hidden visit is in the top {k}.\n"
                    f"- **Precision@{k}**: hits divided by {k}.\n"
                    f"- **MAP@{k}**: rewards putting the hidden visit near the top (1 at rank 1, 1/2 at rank 2, ...).\n"
                    f"- **NDCG@{k}**: like MAP with a gentler, logarithmic discount by rank.\n"
                    "- **RMSE / MAE**: rating prediction error in stars.")
