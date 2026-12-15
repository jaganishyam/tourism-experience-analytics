import calendar

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src.config import MODE_COLORS, VISIT_MODES
from ui import charts, data
from ui.theme import explain, page_header

data.require_outputs()
full = data.master()

page_header("Exploratory analysis",
            "Who the travellers are, where they go, how they travel and how happy they are. Use the filters to "
            "narrow everything on this page.")

# ---------------- filters in one row ----------------
f1, f2, f3 = st.columns([1.3, 1.5, 1.2])
yr = f1.slider("Years", int(full.VisitYear.min()), int(full.VisitYear.max()),
               (int(full.VisitYear.min()), int(full.VisitYear.max())))
conts = sorted(full.UserContinent.unique())
sel_c = f2.multiselect("Traveller continents", conts, placeholder="All continents")
sel_m = f3.multiselect("Visit modes", VISIT_MODES, placeholder="All modes")
m = full[full.VisitYear.between(*yr)]
if sel_c:
    m = m[m.UserContinent.isin(sel_c)]
if sel_m:
    m = m[m.VisitMode.isin(sel_m)]
if m.empty:
    st.info("No visits match these filters. Widen the year range or clear a filter.")
    st.stop()
st.caption(f"{len(m):,} visits by {m.UserId.nunique():,} travellers in view")

t1, t2, t3, t4, t5, t6 = st.tabs(["Where travellers come from", "Attractions and types", "Visit mode and demographics",
                                  "Ratings", "Trends over time", "Correlations"])

# =====================================================================================
with t1:
    by_country = (m[m.UserCountry != "Unknown"].groupby("UserCountry")
                  .agg(Visits=("TransactionId", "size"), Travellers=("UserId", "nunique"), AvgRating=("Rating", "mean"))
                  .reset_index())
    animate = st.toggle("Play the map year by year", value=False)
    if animate:
        yearly = (m[m.UserCountry != "Unknown"].groupby(["VisitYear", "UserCountry"]).size()
                  .rename("Visits").reset_index().sort_values("VisitYear"))
        fig = px.choropleth(yearly, locations="UserCountry", locationmode="country names", color="Visits",
                            animation_frame="VisitYear", color_continuous_scale=charts.SEQUENTIAL,
                            range_color=(0, yearly.Visits.quantile(.98)))
    else:
        fig = px.choropleth(by_country, locations="UserCountry", locationmode="country names", color="Visits",
                            hover_data={"Travellers": ":,", "AvgRating": ":.2f"}, color_continuous_scale=charts.SEQUENTIAL)
    fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth", bgcolor="rgba(0,0,0,0)",
                    landcolor="#E9EFF0", showcountries=True, countrycolor="#FFFFFF")
    charts.show(fig, height=430, title="Visits by traveller's home country")
    top_c = by_country.nlargest(1, "Visits")
    explain("Darker countries send more visitors. Press play to watch each year's source markets.",
            f"{top_c.UserCountry.iat[0] if len(top_c) else '-'} is the largest source market in this view, so "
            "marketing spend and local-language content pay off most there.")

    c1, c2 = st.columns(2)
    with c1:
        cc = m[m.UserContinent != "Unknown"].groupby("UserContinent").UserId.nunique().sort_values()
        fig = px.bar(x=cc.values, y=cc.index, orientation="h", text=[f"{v:,}" for v in cc.values],
                     color_discrete_sequence=[charts.SINGLE])
        fig.update_layout(xaxis_title="Travellers", yaxis_title="")
        charts.show(fig, height=320, title="Travellers by continent")
    with c2:
        rr = m[m.UserRegion != "Unknown"].groupby("UserRegion").UserId.nunique().nlargest(10).sort_values()
        fig = px.bar(x=rr.values, y=rr.index, orientation="h", text=[f"{v:,}" for v in rr.values],
                     color_discrete_sequence=[charts.SINGLE])
        fig.update_layout(xaxis_title="Travellers", yaxis_title="")
        charts.show(fig, height=320, title="Top 10 regions")
    share = cc / cc.sum()
    explain("How the traveller base splits across continents and regions.",
            f"{share.index[-1]} accounts for {share.iat[-1]:.0%} of travellers; the top regions are where targeted "
            "promotions reach the most people.")

    ct = m[m.UserCountry != "Unknown"].groupby("UserCountry").agg(Visits=("TransactionId", "size"),
                                                                  AvgRating=("Rating", "mean")).nlargest(12, "Visits")
    mu = m.Rating.mean()
    fig = px.bar(ct.reset_index().sort_values("Visits"), x="Visits", y="UserCountry", orientation="h",
                 color="AvgRating", color_continuous_scale=charts.SEQUENTIAL, text="Visits",
                 range_color=(min(ct.AvgRating.min(), mu - .3), max(ct.AvgRating.max(), mu + .3)))
    fig.update_layout(yaxis_title="", coloraxis_colorbar_title="Avg rating")
    charts.show(fig, height=420, title="Top 12 countries: volume and satisfaction")
    explain("Bar length is visit volume; colour is the average rating from that country.",
            "Large but paler markets are big audiences that are less delighted: worth a closer look at their expectations.")

# =====================================================================================
with t2:
    a = (m.groupby(["Attraction", "AttractionType"]).agg(Visits=("TransactionId", "size"), AvgRating=("Rating", "mean"))
         .reset_index())
    top = a.nlargest(15, "Visits").sort_values("Visits")
    fig = px.bar(top, x="Visits", y="Attraction", orientation="h", color="AvgRating", text="Visits",
                 color_continuous_scale=charts.SEQUENTIAL, hover_data={"AttractionType": True, "AvgRating": ":.2f"})
    fig.update_layout(yaxis_title="", coloraxis_colorbar_title="Avg rating")
    charts.show(fig, height=480, title="Most visited attractions")
    explain("The 15 busiest attractions, coloured by average rating.",
            f"{top.Attraction.iat[-1]} is the main hotspot. Hotspots need crowd management; well-rated but quieter "
            "places are good candidates to promote.")

    lab = a.nlargest(8, "Visits").Attraction
    a["Label"] = np.where(a.Attraction.isin(lab) | (a.AvgRating == a.AvgRating.max()) | (a.AvgRating == a.AvgRating.min()),
                          a.Attraction, "")
    fig = px.scatter(a, x="Visits", y="AvgRating", size="Visits", hover_name="Attraction", text="Label",
                     hover_data={"AttractionType": True, "Label": False, "AvgRating": ":.2f"},
                     size_max=34, log_x=True, color_discrete_sequence=[charts.SINGLE])
    fig.update_traces(textposition="top center", textfont=dict(size=11, color=charts.INK),
                      marker=dict(opacity=.75, line=dict(color="#F2F6F7", width=2)))
    fig.add_hline(y=a.AvgRating.mean(), line_dash="dot", line_color=charts.ACCENT,
                  annotation_text="average rating", annotation_font_color=charts.MUTED)
    fig.update_layout(xaxis_title="Visits (log scale)", yaxis_title="Average rating")
    charts.show(fig, height=460, title="Popularity vs satisfaction for every attraction")
    explain("Each bubble is an attraction. Right means popular, up means well rated.",
            "Top-left bubbles are hidden gems to promote; bottom-right bubbles are busy places where service "
            "improvements would help the most visitors.")

    ty = m.groupby("AttractionType").agg(Visits=("TransactionId", "size"), AvgRating=("Rating", "mean")).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        d = ty.sort_values("Visits")
        fig = px.bar(d, x="Visits", y="AttractionType", orientation="h", color_discrete_sequence=[charts.SINGLE])
        fig.update_layout(yaxis_title="")
        charts.show(fig, height=420, title="Attraction types by visits")
    with c2:
        d = ty.sort_values("AvgRating")
        fig = px.bar(d, x="AvgRating", y="AttractionType", orientation="h", color_discrete_sequence=[charts.ACCENT],
                     text=d.AvgRating.round(2))
        fig.update_layout(yaxis_title="", xaxis_title="Average rating", xaxis_range=[max(0, d.AvgRating.min() - .5), 5])
        charts.show(fig, height=420, title="Attraction types by average rating")
    explain("Left: what people visit most. Right: what people enjoy most.",
            "When a type ranks high on the right but low on the left, it is under-promoted relative to how much "
            "visitors like it.")

    race = (m.groupby(["VisitYear", "Attraction"]).size().rename("Visits").reset_index())
    keep = race.groupby("Attraction").Visits.sum().nlargest(10).index
    race = race[race.Attraction.isin(keep)]
    grid = pd.MultiIndex.from_product([sorted(race.VisitYear.unique()), keep], names=["VisitYear", "Attraction"])
    race = race.set_index(["VisitYear", "Attraction"]).reindex(grid, fill_value=0).reset_index()
    fig = px.bar(race, x="Visits", y="Attraction", orientation="h", animation_frame="VisitYear",
                 range_x=[0, race.Visits.max() * 1.1], color_discrete_sequence=[charts.SINGLE])
    fig.update_layout(yaxis={"categoryorder": "total ascending", "title": ""})
    charts.show(fig, height=440, title="Top 10 attractions, year by year (press play)")
    explain("Yearly visits for the ten most visited attractions overall.",
            "Shows which hotspots are rising or fading, so promotions can follow the momentum.")

# =====================================================================================
with t3:
    mix = pd.crosstab(m.UserContinent, m.VisitMode, normalize="index").reindex(columns=VISIT_MODES, fill_value=0)
    mix = mix.loc[m.UserContinent.value_counts().index]
    fig = go.Figure()
    for mode in VISIT_MODES:
        fig.add_bar(y=mix.index, x=mix[mode], name=mode, orientation="h", marker_color=MODE_COLORS[mode],
                    marker_line=dict(color="#F2F6F7", width=2),
                    hovertemplate=f"%{{y}}<br>{mode}: %{{x:.1%}}<extra></extra>")
    fig.update_layout(barmode="stack", xaxis_tickformat=".0%", xaxis_title="Share of visits", yaxis_autorange="reversed")
    charts.show(fig, height=360, title="Visit mode mix by traveller continent")
    ct = pd.crosstab(m.UserContinent, m.VisitMode)
    if ct.shape[0] > 1 and ct.shape[1] > 1:
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
        stat_txt = f"Chi-square test: χ² = {chi2:,.0f}, p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}, Cramér's V = {v:.2f}."
    else:
        stat_txt = "Select more than one continent and mode to run the chi-square test."
    explain("Each bar splits one continent's visits into travel parties. " + stat_txt,
            "Visit mode depends on where people come from, so campaigns should change by source market "
            "(family packages in one market, couples' offers in another).")

    c1, c2 = st.columns(2)
    with c1:
        ht = pd.crosstab(m.AttractionType, m.VisitMode, normalize="columns").reindex(columns=VISIT_MODES, fill_value=0)
        fig = px.imshow(ht, color_continuous_scale=charts.SEQUENTIAL, aspect="auto", text_auto=".0%")
        fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        charts.show(fig, height=480, title="Which attraction types each party visits")
    with c2:
        reg = pd.crosstab(m.UserRegion, m.VisitMode, normalize="index").reindex(columns=VISIT_MODES, fill_value=0)
        reg = reg.loc[m.UserRegion.value_counts().index[:12]]
        fig = px.imshow(reg, color_continuous_scale=charts.SEQUENTIAL, aspect="auto", text_auto=".0%")
        fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        charts.show(fig, height=480, title="Visit mode share in the top 12 regions")
    explain("Left: within each visit mode, where those visits go (columns add up to 100%). Right: within each region, "
            "how people travel (rows add up to 100%).",
            "Pair attraction types with the party most likely to visit them when building packages.")

    vm = m.VisitMode.value_counts().reindex(VISIT_MODES).fillna(0)
    fig = go.Figure(go.Bar(x=vm.index, y=vm.values, marker_color=[MODE_COLORS[x] for x in vm.index],
                           text=[f"{v / vm.sum():.0%}" for v in vm.values], textposition="outside"))
    fig.update_layout(yaxis_title="Visits")
    charts.show(fig, height=320, title="Overall visit mode distribution")
    explain("How often each travel party appears.", "The classes are imbalanced, which is why the classifier is judged on "
            "weighted and macro F1, not just accuracy.")

# =====================================================================================
with t4:
    c1, c2 = st.columns(2)
    with c1:
        rd = m.Rating.value_counts().sort_index()
        fig = go.Figure(go.Bar(x=rd.index, y=rd.values, marker_color=[charts.SEQUENTIAL[min(4, i)] for i in range(5)][:len(rd)],
                               text=[f"{v / rd.sum():.0%}" for v in rd.values], textposition="outside"))
        fig.update_layout(xaxis_title="Rating", yaxis_title="Visits", xaxis_dtick=1)
        charts.show(fig, height=340, title="Rating distribution")
    with c2:
        fig = go.Figure()
        for mode in VISIT_MODES:
            sub = m[m.VisitMode == mode]
            if len(sub):
                fig.add_bar(x=[mode], y=[sub.Rating.mean()], marker_color=MODE_COLORS[mode], name=mode,
                            error_y=dict(type="data", array=[1.96 * sub.Rating.std() / np.sqrt(len(sub))],
                                         color=charts.MUTED, thickness=1.2),
                            text=[f"{sub.Rating.mean():.2f}"], textposition="inside")
        fig.update_layout(showlegend=False, yaxis_range=[max(0, m.Rating.mean() - 1), 5], yaxis_title="Average rating")
        charts.show(fig, height=340, title="Average rating by visit mode (95% CI)")
    groups = [g.Rating for _, g in m.groupby("VisitMode")]
    if len(groups) > 1:
        h, p = stats.kruskal(*groups)
        kw = f"Kruskal-Wallis test across modes: H = {h:,.1f}, p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}."
    else:
        kw = ""
    explain(f"Ratings are skewed towards 4 and 5 ({(m.Rating >= 4).mean():.0%} of visits). {kw}",
            "Most visitors are satisfied, so the real signal is in the minority of 1–3 ratings; the rating model is "
            "used to flag where those are likely.")

    ar = (m.groupby("Attraction").Rating.agg(["mean", "std", "size"]).query("size >= 20").sort_values("mean"))
    ar["ci"] = 1.96 * ar["std"] / np.sqrt(ar["size"])
    fig = go.Figure(go.Scatter(x=ar["mean"], y=ar.index, mode="markers",
                               marker=dict(size=10, color=charts.SINGLE, line=dict(color="#F2F6F7", width=2)),
                               error_x=dict(type="data", array=ar["ci"], color=charts.MUTED, thickness=1.2),
                               hovertemplate="%{y}<br>avg %{x:.2f}<extra></extra>"))
    fig.add_vline(x=m.Rating.mean(), line_dash="dot", line_color=charts.ACCENT)
    fig.update_layout(xaxis_title="Average rating (95% CI)", yaxis_title="")
    charts.show(fig, height=max(380, 20 * len(ar)), title="Average rating per attraction")
    explain("Dots are averages, whiskers are 95% confidence intervals, the dotted line is the overall average.",
            "Attractions whose whole interval sits left of the line are reliably below average: candidates for "
            "corrective action.")

    rg = (m.groupby("UserRegion").Rating.agg(["mean", "size"]).query("size >= 30").sort_values("mean").reset_index())
    fig = px.bar(rg, x="mean", y="UserRegion", orientation="h", color_discrete_sequence=[charts.SINGLE],
                 text=rg["mean"].round(2))
    fig.update_layout(xaxis_title="Average rating", yaxis_title="", xaxis_range=[max(0, rg["mean"].min() - .4), 5])
    charts.show(fig, height=max(340, 24 * len(rg)), title="Average rating by traveller region")
    explain("How satisfied travellers from each region are, on average.",
            "Lower-rating regions may need different expectations set before the trip, such as language support or guides.")

    fig = px.box(m, x="AttractionType", y="Rating", color_discrete_sequence=[charts.SINGLE], points=False)
    fig.update_layout(xaxis_title="", yaxis_title="Rating", xaxis_tickangle=-35)
    charts.show(fig, height=420, title="Rating spread by attraction type (outlier check)")
    explain("Boxes show the middle 50% of ratings; points beyond the whiskers are unusually low or high ratings.",
            "Ratings outside 1–5 were removed during cleaning; the remaining low ratings are genuine opinions, so they are kept.")

# =====================================================================================
with t5:
    yearly = m.groupby("VisitYear").agg(Visits=("TransactionId", "size"), AvgRating=("Rating", "mean")).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(yearly, x="VisitYear", y="Visits", markers=True, color_discrete_sequence=[charts.SINGLE])
        fig.update_traces(line_width=2, marker_size=8)
        fig.update_layout(xaxis_title="", xaxis_dtick=1)
        charts.show(fig, height=320, title="Visits per year")
    with c2:
        fig = px.line(yearly, x="VisitYear", y="AvgRating", markers=True, color_discrete_sequence=[charts.ACCENT])
        fig.update_traces(line_width=2, marker_size=8)
        fig.update_layout(xaxis_title="", yaxis_title="Average rating", xaxis_dtick=1)
        charts.show(fig, height=320, title="Average rating per year")
    explain("Volume and satisfaction over time, shown on separate charts because they use different scales.",
            f"Volume peaked in {int(yearly.loc[yearly.Visits.idxmax(), 'VisitYear'])}; planning should track recovery "
            "against that peak.")

    mon = m.groupby(["VisitMonth", "Season"]).size().rename("Visits").reset_index()
    mon["Month"] = mon.VisitMonth.map(lambda x: calendar.month_abbr[x])
    fig = px.bar(mon, x="Month", y="Visits", color="Season",
                 color_discrete_map={"Dry season": charts.ACCENT, "Wet season": charts.SINGLE})
    fig.update_layout(xaxis_title="")
    charts.show(fig, height=330, title="Seasonality: visits by month")
    explain("Monthly visits, coloured by Indonesia's dry (April–October) and wet season.",
            "Peak months need more staff and capacity; quiet months are where discounts and events lift demand.")

    hm = m.pivot_table(index="VisitYear", columns="VisitMonth", values="TransactionId", aggfunc="size", fill_value=0)
    hm.columns = [calendar.month_abbr[c] for c in hm.columns]
    fig = px.imshow(hm, color_continuous_scale=charts.SEQUENTIAL, aspect="auto")
    fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_colorbar_title="Visits")
    charts.show(fig, height=380, title="Year × month heatmap")
    explain("Every cell is one month; darker means busier.", "Shows whether the seasonal pattern holds every year or shifts.")

    tm = pd.crosstab(m.VisitYear, m.VisitMode, normalize="index").reindex(columns=VISIT_MODES, fill_value=0)
    fig = go.Figure()
    for mode in VISIT_MODES:
        fig.add_scatter(x=tm.index, y=tm[mode], name=mode, mode="lines+markers", line=dict(color=MODE_COLORS[mode], width=2),
                        marker=dict(size=7))
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Share of visits", xaxis_dtick=1)
    charts.show(fig, height=340, title="How the travel-party mix changes over the years")
    explain("Share of each visit mode per year.", "A growing share signals a segment to invest in.")

# =====================================================================================
with t6:
    num = m[["Rating", "VisitYear", "VisitMonth", "AttractionAvgRating", "AttractionVisitCount",
             "UserVisitCount", "UserAvgRating", "IsRepeatTraveller"]]
    corr = num.corr(method="spearman")
    fig = px.imshow(corr, color_continuous_scale=charts.DIVERGING, zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
    fig.update_layout(coloraxis_colorbar_title="ρ")
    charts.show(fig, height=480, title="Spearman correlation between numeric features")
    explain("Spearman ρ (rank correlation, robust to the skewed ratings). Red is positive, blue negative. "
            "UserAvgRating and AttractionAvgRating include the visit itself, so they are shown for description only.",
            "Rating moves with the attraction's and the traveller's typical ratings, which is why the models use "
            "leakage-safe versions of exactly these history features.")

    cats = ["VisitMode", "UserContinent", "AttractionType", "Season", "SatisfactionBand", "VisitQuarter"]

    def cramers_v(x, y):
        ct = pd.crosstab(x, y)
        if min(ct.shape) < 2:
            return np.nan
        chi2 = stats.chi2_contingency(ct)[0]
        return np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))

    cv = pd.DataFrame([[cramers_v(m[a], m[b]) if a != b else 1.0 for b in cats] for a in cats], index=cats, columns=cats)
    fig = px.imshow(cv, color_continuous_scale=charts.SEQUENTIAL, zmin=0, zmax=1, text_auto=".2f", aspect="auto")
    fig.update_layout(coloraxis_colorbar_title="V")
    charts.show(fig, height=440, title="Cramér's V between categorical features")
    explain("Cramér's V measures association between categories (0 = none, 1 = perfect).",
            "Shows which categorical inputs carry information about the visit mode and the satisfaction band.")
