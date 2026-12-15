import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODE_COLORS, VISIT_MODES
from ui import charts, data
from ui.theme import explain, facts, page_header

data.require_outputs()
seg = data.segments()
prof = data.profiles()
if not seg or "Segment" not in prof:
    st.warning("Segments were not found. Run `python run_pipeline.py` to create them.")
    st.stop()
s = pd.DataFrame(seg["segments"])

page_header("Traveller segments",
            "Travellers grouped by how they travel: how often, how happily, how varied their choices are and who they "
            "travel with. Each segment comes with a promotion idea.")

facts([(str(seg["best_k"]), "segments (K-Means)"), (f"{len(prof):,}", "travellers segmented"),
       (f"{max(seg['silhouette'].values()):.2f}", "silhouette score"), (f"{seg['overall_avg_rating']:.2f}", "average rating")])

d = s.sort_values("Travellers")
fig = go.Figure(go.Bar(x=d.Travellers, y=d.Segment, orientation="h", marker_color=[MODE_COLORS[x] for x in d.DominantMode],
                       text=[f"{v:,} ({p:.0%})" for v, p in zip(d.Travellers, d.Share)], textposition="outside",
                       customdata=d.DominantMode, hovertemplate="%{y}<br>%{x:,} travellers<br>main mode: %{customdata}<extra></extra>"))
fig.update_layout(xaxis_title="Travellers", xaxis_range=[0, d.Travellers.max() * 1.25])
charts.show(fig, height=max(300, 52 * len(d)), title="Segment sizes (colour = main visit mode)")
explain("How many travellers fall into each segment; bar colour is the segment's main travel party.",
        "The biggest segments deserve always-on campaigns; small but delighted segments are good for referral offers.")

c1, c2 = st.columns([1.2, 1])
with c1:
    hm = s.set_index("Segment")[[f"Share_{m}" for m in VISIT_MODES]]
    hm.columns = VISIT_MODES
    fig = px.imshow(hm, color_continuous_scale=charts.SEQUENTIAL, zmin=0, zmax=1, text_auto=".0%", aspect="auto")
    fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_showscale=False)
    charts.show(fig, height=max(320, 50 * len(s)), title="Visit mode mix inside each segment")
with c2:
    d2 = s.sort_values("AvgRating")
    fig = px.bar(d2, x="AvgRating", y="Segment", orientation="h", text=d2.AvgRating.round(2),
                 color_discrete_sequence=[charts.SINGLE])
    fig.add_vline(x=seg["overall_avg_rating"], line_dash="dot", line_color=charts.ACCENT)
    fig.update_layout(xaxis_range=[max(0, d2.AvgRating.min() - .5), 5], yaxis_title="", xaxis_title="Average rating")
    charts.show(fig, height=max(320, 50 * len(s)), title="Satisfaction by segment")
explain("Left: who each segment travels with. Right: how happy they are versus the overall average (dotted line).",
        "Segments below the line need service recovery; segments above it are the best audience for reviews and referrals.")

st.markdown("## Segment explorer")
name = st.selectbox("Segment", s.sort_values("Travellers", ascending=False).Segment)
row = s[s.Segment == name].iloc[0]
members = prof[prof.Segment == name]
facts([(f"{row.Travellers:,}", "travellers"), (f"{row.AvgVisits:.2f}", "visits per traveller"),
       (f"{row.AvgRating:.2f}", "average rating"), (row.DominantMode, "main visit mode"), (row.TopContinent, "top continent")])
st.markdown(f"**Promotion idea:** {row.Promotion}.")
c1, c2 = st.columns(2)
with c1:
    cc = members.UserContinent.value_counts().head(6).sort_values()
    fig = px.bar(x=cc.values, y=cc.index, orientation="h", color_discrete_sequence=[charts.SINGLE])
    fig.update_layout(xaxis_title="Travellers", yaxis_title="")
    charts.show(fig, height=280, title="Where they come from")
with c2:
    ft = members.FavouriteType.value_counts().head(6).sort_values()
    fig = px.bar(x=ft.values, y=ft.index, orientation="h", color_discrete_sequence=[charts.ACCENT])
    fig.update_layout(xaxis_title="Travellers", yaxis_title="")
    charts.show(fig, height=280, title="Their favourite attraction types")

with st.expander("How the number of segments was chosen"):
    sil = pd.Series({int(k): v for k, v in seg["silhouette"].items()}).sort_index()
    fig = px.line(x=sil.index, y=sil.values, markers=True, color_discrete_sequence=[charts.SINGLE])
    fig.update_layout(xaxis_title="Number of segments (k)", yaxis_title="Silhouette score", xaxis_dtick=1)
    charts.show(fig, height=280, title="Silhouette score by k (higher = better separated)")
    st.markdown("Features used: number of visits (log), average rating, rating spread, number of attraction types explored "
                "and the share of trips in each visit mode, all standardised before clustering.")
