import pandas as pd
import streamlit as st

from src import config as C
from ui import data
from ui.theme import insight_entry, page_header

data.require_outputs()
ins = data.insights()
met = data.metrics()

page_header("Insights and report",
            "The findings that matter for decisions, each with an action. Every number is computed from the data during "
            "the pipeline run.")

use_cases = ["All"] + sorted({i["use_case"] for i in ins.get("insights", [])})
pick = st.radio("Business use case", use_cases, horizontal=True)
for i in ins.get("insights", []):
    if pick in ("All", i["use_case"]):
        insight_entry(i["title"], i["use_case"], i["finding"], i["action"])

st.markdown("## Statistical evidence")
tests = pd.DataFrame(ins.get("tests", []))
if len(tests):
    tests["p_value"] = tests["p_value"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}")
    st.dataframe(tests.rename(columns={"test": "Test", "statistic": "Statistic", "p_value": "p-value", "effect": "Effect size",
                                       "reading": "Reading"}), hide_index=True, width="stretch")

st.markdown("## Results at a glance")
reg = pd.DataFrame(met["regression"]["table"]).set_index("Model").loc[met["regression"]["best"]]
clf = pd.DataFrame(met["classification"]["table"]).set_index("Model").loc[met["classification"]["best"]]
rk = met["recommendation"]["k"]
rec = pd.DataFrame(met["recommendation"]["ranking"]).set_index("Approach")
best_rec = rec[f"MAP@{rk}"].idxmax()
st.dataframe(pd.DataFrame([
    ["Regression: rating", met["regression"]["best"], f"R² {reg.Test_R2:.3f}, RMSE {reg.Test_RMSE:.3f}, MAE {reg.Test_MAE:.3f}"],
    ["Classification: visit mode", met["classification"]["best"],
     f"Accuracy {clf.Test_Accuracy:.1%}, weighted F1 {clf.Test_F1_w:.3f}, macro F1 {clf.Test_F1_macro:.3f}"],
    ["Recommendation", best_rec, f"HitRate@{rk} {rec.loc[best_rec, f'HitRate@{rk}']:.1%}, MAP@{rk} {rec.loc[best_rec, f'MAP@{rk}']:.3f}"],
], columns=["Task", "Selected approach", "Test performance"]), hide_index=True, width="stretch")

st.markdown("## Brief checklist")
st.dataframe(pd.DataFrame([
    ["Data preparation: completeness and documentation", "Data preparation page, cleaning log, Project_Report.md"],
    ["EDA: depth and statistical methods", "Exploratory analysis page (chi-square, Kruskal-Wallis, Spearman, Cramér's V)"],
    ["Visualisation: charts, maps, interactivity", "Choropleth map with yearly playback, animated rankings, filters"],
    ["Model performance and comparison", "Rating prediction and Visit mode prediction pages (6 models each, with baselines)"],
    ["Recommendation accuracy (MAP / RMSE)", "Recommendations page, 'How good are they?' tab"],
    ["Business insights: hotspots and trends", "This page"],
    ["Streamlit app: user inputs → visit mode + recommendations", "Trip planner"],
    ["SQL", "SQL analysis page, sql/schema.sql, sql/analysis_queries.sql"],
], columns=["Brief requirement", "Where it is covered"]), hide_index=True, width="stretch")

st.markdown("## Downloads")
c1, c2, c3 = st.columns(3)
if C.REPORT_MD.exists():
    c1.download_button("Project report (Markdown)", C.REPORT_MD.read_bytes(), "Project_Report.md", "text/markdown")
c2.download_button("Cleaned dataset (CSV)", C.MASTER_CSV.read_bytes(), "tourism_master_clean.csv", "text/csv")
c3.download_button("Traveller profiles and segments (CSV)", C.USER_PROFILES_CSV.read_bytes(), "user_profiles.csv", "text/csv")
if C.REPORT_MD.exists():
    with st.expander("Read the full report"):
        st.markdown(C.REPORT_MD.read_text())
