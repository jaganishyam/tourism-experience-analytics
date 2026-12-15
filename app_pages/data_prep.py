import pandas as pd
import plotly.express as px
import streamlit as st

from src import config as C
from ui import charts, data
from ui.theme import explain, facts, page_header

data.require_outputs()
rep, m = data.cleaning(), data.master()

page_header("Data preparation",
            "Nine raw tables were cleaned, checked for consistency and joined into one analysis-ready dataset. "
            "Every fix is logged below with the number of rows it touched.")

fin = rep["final"]
raw_tx = rep["raw_shapes"]["transaction"][0]
facts([(f"{raw_tx:,}", "raw visit rows"), (f"{fin['transactions']:,}", "clean visits"),
       (f"{fin['users_with_visits']:,}", "travellers with visits"), (str(fin["attractions"]), "attractions"),
       (f"{fin['years'][0]}–{fin['years'][1]}", "years covered")])

tab1, tab2, tab3, tab4 = st.tabs(["The nine tables", "Cleaning log", "Preprocessing and features", "Final dataset"])

with tab1:
    st.markdown("### How the tables connect")
    st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#0E6E7E", fontname="Helvetica", fontsize=11, fontcolor="#17262E"];
  edge [color="#55666E", arrowsize=.6, fontname="Helvetica", fontsize=9, fontcolor="#55666E"];
  Transaction [fillcolor="#FCEFD2", color="#E8A317", label="Transaction\\nvisits, ratings, visit mode"];
  User [label="User\\nwhere travellers live"]; Item [label="Item\\nattractions"]; Mode [label="Mode\\nvisit modes"];
  Type [label="Type\\nattraction types"]; City; Country; Region; Continent;
  Transaction -> User [label="UserId"]; Transaction -> Item [label="AttractionId"]; Transaction -> Mode [label="VisitMode"];
  Item -> Type [label="AttractionTypeId"]; Item -> City [label="AttractionCityId"];
  User -> City [label="CityId"]; User -> Country; User -> Region; User -> Continent;
  City -> Country [label="CountryId"]; Country -> Region [label="RegionId"]; Region -> Continent [label="ContinentId"];
}""", width="stretch")
    purpose = {
        "transaction": "Each visit: who, which attraction, when, visit mode and rating",
        "user": "Each traveller's continent, region, country and city",
        "city": "City names, linked to countries",
        "type": "Attraction categories (Beaches, Religious Sites, ...)",
        "mode": "Visit modes (Business, Couples, Family, Friends, Solo)",
        "continent": "Continent names",
        "country": "Country names, linked to regions",
        "region": "Region names, linked to continents",
        "item": "Attraction name, type, city and address",
    }
    rows = [{"Table": t.title(), "File": rep["raw_files"].get(t, ""), "Rows": rep["raw_shapes"][t][0],
             "Columns": rep["raw_shapes"][t][1], "Missing cells": sum(rep["raw_missing"].get(t, {}).values()),
             "Purpose": purpose[t]} for t in purpose]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    explain("The transaction table is the fact table; the other eight describe travellers, places and attraction types.",
            "Joining them lets every visit carry the traveller's location and the attraction's details, which all three "
            "models need.")

with tab2:
    log = pd.DataFrame(rep["steps"])
    log = log[log.step != "Summary"]
    st.dataframe(log.rename(columns={"table": "Table", "step": "Step", "detail": "What was done",
                                     "rows_affected": "Rows affected"}),
                 hide_index=True, width="stretch")
    fixes = log[(log.rows_affected > 0) & (log.step != "Standardise dates")]
    if len(fixes):
        fig = px.bar(fixes.assign(label=fixes.table.str.title() + ": " + fixes.step).sort_values("rows_affected"),
                     x="rows_affected", y="label", orientation="h", text="rows_affected",
                     color_discrete_sequence=[charts.SINGLE])
        fig.update_layout(xaxis_title="Rows affected", yaxis_title="")
        charts.show(fig, height=max(260, 36 * len(fixes)), title="Where the cleaning effort went")
    explain("Duplicates, ratings outside 1–5, impossible months, placeholder visit modes and inconsistent city "
            "spellings were fixed or removed; missing locations were filled from the city → country → region → "
            "continent hierarchy.",
            "The models learn only from valid, consistent records, and no traveller is lost just because a city is missing.")

with tab3:
    st.markdown("### Feature engineering")
    st.markdown(
        "- **Encoding.** VisitMode, Continent, Country and AttractionType are integer-coded; linear models one-hot "
        "encode them, tree models use the codes directly.\n"
        "- **User profiles.** For every traveller: number of visits, average rating, average rating per visit mode, "
        "share of trips per visit mode and number of attraction types explored.\n"
        "- **Attraction profiles.** Popularity, average rating, visit-mode mix and the continents its visitors come from.\n"
        "- **History without leakage.** Model features such as *the attraction's previous average rating* are computed "
        "out-of-fold on the training data, so a visit never sees its own rating or visit mode.\n"
        "- **Calendar.** Month as sine and cosine (December sits next to January) and Indonesia's dry vs wet season.\n"
        "- **Normalisation.** `Rating_scaled = (Rating − 1) / 4`; numeric model inputs are standardised for linear models.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(m, x="Rating", color_discrete_sequence=[charts.SINGLE])
        fig.update_layout(bargap=.35, yaxis_title="Visits")
        charts.show(fig, height=280, title="Rating (original 1–5 scale)")
    with c2:
        fig = px.histogram(m, x="Rating_scaled", color_discrete_sequence=[charts.ACCENT])
        fig.update_layout(bargap=.35, yaxis_title="Visits", xaxis_title="Rating_scaled")
        charts.show(fig, height=280, title="Rating after min-max scaling (0–1)")
    explain("Scaling changes the units, not the shape of the distribution.",
            "Scaled inputs help gradient-based models such as logistic and ridge regression converge reliably.")
    st.markdown("#### User-level profile sample")
    st.dataframe(data.profiles().head(8), hide_index=True, width="stretch")

with tab4:
    st.markdown(f"The consolidated dataset has **{len(m):,} rows** and **{m.shape[1]} columns**.")
    st.dataframe(m.head(200), hide_index=True, width="stretch", height=320)
    desc = m[["Rating", "VisitYear", "VisitMonth", "AttractionVisitCount", "UserVisitCount", "UserAvgRating"]].describe().T
    st.markdown("#### Summary statistics")
    st.dataframe(desc.round(2), width="stretch")
    st.download_button("Download the cleaned dataset (CSV)", C.MASTER_CSV.read_bytes(),
                       file_name="tourism_master_clean.csv", mime="text/csv")
