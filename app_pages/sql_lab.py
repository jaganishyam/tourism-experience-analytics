import re

import pandas as pd
import plotly.express as px
import streamlit as st

from src import config as C
from src.sql_db import load_named_queries
from ui import charts, data
from ui.theme import explain, page_header

data.require_outputs()
page_header("SQL analysis",
            "The cleaned tables also live in a SQLite database. Pick a business question to see the SQL behind it and "
            "the answer, or write your own read-only query.")

if not C.SQLITE_DB.exists():
    st.warning("The SQLite database was not found. Run `python run_pipeline.py` to create it.")
    st.stop()

queries = load_named_queries()
con = data.sql_connection()

name = st.selectbox("Business question", list(queries))
sql = queries[name]
c1, c2 = st.columns([1, 1.2], gap="large")
with c1:
    st.code(sql, language="sql")
with c2:
    df = pd.read_sql_query(sql, con)
    st.dataframe(df, hide_index=True, width="stretch")

num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
label_col = df.columns[0]
plot_cols = [c for c in num_cols if c != label_col]
if plot_cols and len(df) > 1:
    metric = st.radio("Chart this column", plot_cols, horizontal=True)
    d = df.copy()
    d[label_col] = d[label_col].astype(str)
    if len(d) > 8 or d[label_col].str.len().max() > 12:
        fig = px.bar(d.iloc[::-1], x=metric, y=label_col, orientation="h", color_discrete_sequence=[charts.SINGLE])
        fig.update_layout(yaxis_title="")
    else:
        fig = px.bar(d, x=label_col, y=metric, color_discrete_sequence=[charts.SINGLE])
        fig.update_layout(xaxis_title="")
    charts.show(fig, height=max(300, 28 * len(d)), title=name)

explain("Each question is answered with joins across the normalised tables (visit, traveller, attraction, and the lookups).",
        "SQL gives analysts and BI tools the same answers as the Python analysis, straight from the database.")

st.markdown("## Write your own query")
with st.expander("Tables and columns"):
    for t in ["visit", "traveller", "attraction", "attraction_type", "visit_mode", "continent", "region", "country", "city"]:
        cols = pd.read_sql_query(f"PRAGMA table_info({t})", con)
        st.markdown(f"**{t}**: " + ", ".join(cols.name))
custom = st.text_area("SQL (SELECT or WITH only)", "SELECT VisitYear, COUNT(*) AS visits\nFROM visit\nGROUP BY VisitYear\nORDER BY VisitYear;",
                      height=140)
if st.button("Run query", type="primary"):
    if not re.match(r"^\s*(select|with)\b", custom, re.I) or re.search(r"\b(insert|update|delete|drop|alter|attach|pragma)\b", custom, re.I):
        st.error("Only read-only SELECT or WITH queries can run here.")
    else:
        try:
            st.dataframe(pd.read_sql_query(custom, con).head(500), hide_index=True, width="stretch")
        except Exception as e:  # show the database's own message so the user can fix the query
            st.error(f"The query did not run: {e}")
