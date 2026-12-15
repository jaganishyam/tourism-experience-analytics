import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODE_COLORS, VISIT_MODES
from ui import charts, data
from ui.theme import boarding_pass, explain, page_header

data.require_outputs()
met = data.metrics()["classification"]
attr = data.attractions()
m = data.master()

page_header("Visit mode prediction",
            "A classifier predicts whether a traveller is visiting for business, as a couple, with family, with friends "
            "or alone. Platforms use it to pick which package to show first; hotels and attractions use it to plan "
            "amenities.")

st.markdown("## Predict a visit mode")
loc = data.location_picker("vm")
c1, c2, c3 = st.columns([2, 1, 1])
visited = attr[attr.Visits.fillna(0) > 0].sort_values("Visits", ascending=False)
att_name = c1.selectbox("Attraction", visited.Attraction, key="vm_att")
month = c2.selectbox("Month", data.MONTHS, index=6, key="vm_month")
year = c3.number_input("Year", int(m.VisitYear.min()), int(m.VisitYear.max()) + 3, int(m.VisitYear.max()), key="vm_year")
if st.button("Predict visit mode", type="primary"):
    st.session_state["vm_go"] = True
if st.session_state.get("vm_go"):
    a_id = int(visited.loc[visited.Attraction == att_name, "AttractionId"].iat[0])
    proba = data.predict_mode(loc, [a_id], year, data.MONTHS.index(month) + 1)
    top = proba.index[0]
    boarding_pass(top, MODE_COLORS[top], float(proba.iat[0]), loc["Country"], f"{month} {year}",
                  f"Visiting {att_name}.",
                  [("From", f"{loc['City']}, {loc['Country']}"), ("Runner-up", f"{proba.index[1]} ({proba.iat[1]:.0%})"),
                   ("Least likely", f"{proba.index[-1]} ({proba.iat[-1]:.0%})")])
    fig = go.Figure(go.Bar(x=proba.values[::-1], y=proba.index[::-1], orientation="h", text=[f"{v:.0%}" for v in proba.values[::-1]],
                           textposition="outside", marker_color=[MODE_COLORS[x] for x in proba.index[::-1]]))
    fig.update_xaxes(tickformat=".0%", range=[0, max(.05, proba.max() * 1.25)])
    charts.show(fig, height=300, title="Probability of each visit mode")

# ---------------- comparison ----------------
st.markdown("## Model comparison")
t = pd.DataFrame(met["table"])
cols = ["Model", "Val_F1_w", "Test_Accuracy", "Test_Precision_w", "Test_Recall_w", "Test_F1_w", "Test_F1_macro", "TrainSeconds"]
st.dataframe(t[cols].style.format(precision=4).highlight_max(
    subset=["Test_Accuracy", "Test_Precision_w", "Test_Recall_w", "Test_F1_w", "Test_F1_macro"], color="#FCEFD2"),
    hide_index=True, width="stretch")
best = met["best"]
c1, c2 = st.columns(2)
for col, metric, title in [(c1, "Test_Accuracy", "Test accuracy"), (c2, "Test_F1_w", "Test weighted F1")]:
    dd = t.sort_values(metric, ascending=False)
    with col:
        fig = go.Figure(go.Bar(x=dd[metric], y=dd.Model, orientation="h", text=dd[metric].round(3),
                               marker_color=[charts.ACCENT if x == best else charts.SINGLE for x in dd.Model]))
        fig.update_layout(yaxis_autorange="reversed", xaxis_tickformat=".0%")
        charts.show(fig, height=300, title=title)
b = t[t.Model == best].iloc[0]
base = t[t.Model.str.startswith("Baseline")].iloc[0]
explain(f"Five classifiers plus a 'most frequent mode' baseline. {best} (highlighted) was chosen on validation weighted F1.",
        f"It is right {b.Test_Accuracy:.0%} of the time versus {base.Test_Accuracy:.0%} for the baseline, a "
        f"{b.Test_Accuracy / max(base.Test_Accuracy, 1e-9):.1f}x lift. Five-way travel-party prediction from location "
        "and timing is hard, so use the probabilities, not only the top guess.")

with st.expander("What the metrics mean"):
    st.markdown("- **Accuracy**: share of visits whose mode was predicted correctly.\n"
                "- **Precision**: of the visits predicted as a mode, how many really were.\n"
                "- **Recall**: of the visits that really were a mode, how many the model found.\n"
                "- **F1**: balance of precision and recall. *Weighted* averages classes by size; *macro* treats every "
                "class equally, so it shows how well rare modes such as Business are handled.")

# ---------------- confusion matrix ----------------
st.markdown("## Where it gets confused")
cm = np.array(met["confusion_matrix"], dtype=float)
cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
c1, c2 = st.columns([1.1, 1])
with c1:
    fig = px.imshow(cmn, x=met["classes"], y=met["classes"], color_continuous_scale=charts.SEQUENTIAL, zmin=0, zmax=1,
                    text_auto=".0%", aspect="auto")
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", coloraxis_showscale=False)
    charts.show(fig, height=400, title=f"Confusion matrix, {best} (rows add to 100%)")
with c2:
    rep = pd.DataFrame(met["report"]).T.loc[VISIT_MODES, ["precision", "recall", "f1-score", "support"]]
    rep["support"] = rep["support"].astype(int)
    st.markdown("#### Per-class results")
    st.dataframe(rep.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:,}"}),
                 width="stretch")
    dist = pd.Series(met["class_distribution"])
    fig = go.Figure(go.Bar(x=dist.index, y=dist.values, marker_color=[MODE_COLORS[x] for x in dist.index]))
    fig.update_layout(yaxis_title="Visits")
    charts.show(fig, height=220, title="Class balance")
worst = rep["recall"].idxmin()
explain("The diagonal shows correct predictions; off-diagonal cells show which modes get mixed up.",
        f"{worst} trips are found least often (recall {rep.loc[worst, 'recall']:.0%}). They are rare and look similar to "
        "other parties at the same attractions, so offers for that group should not rely on the model alone.")

imp = pd.DataFrame(met["importance"]).sort_values("importance")
fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[charts.SINGLE])
fig.update_layout(xaxis_title="Drop in weighted F1 when the feature is shuffled", yaxis_title="")
charts.show(fig, height=440, title="What drives the prediction (permutation importance)")
top3 = ", ".join(imp.sort_values("importance", ascending=False).feature.head(3))
explain("Features ranked by how much the model relies on them. *Share* features are the visit-mode mix seen before "
        "for the traveller (UserHist), their country or continent, and the attraction (previous visitor demographics).",
        f"The strongest drivers are {top3}. Campaign targeting can lean on these signals directly.")
