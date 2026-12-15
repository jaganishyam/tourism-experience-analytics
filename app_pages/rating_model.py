import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import VISIT_MODES
from ui import charts, data
from ui.theme import explain, page_header, rating_meter

data.require_outputs()
met = data.metrics()["regression"]
attr = data.attractions()

page_header("Rating prediction",
            "A regression model estimates the rating (1–5) a traveller would give an attraction from their location, "
            "the visit details and the attraction's track record. It flags where satisfaction is likely to be low "
            "before the visit happens.")

# ---------------- interactive prediction ----------------
st.markdown("## Predict a rating")
loc = data.location_picker("rm")
c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
visited = attr[attr.Visits.fillna(0) > 0].sort_values("Visits", ascending=False)
att_name = c1.selectbox("Attraction", visited.Attraction)
mode = c2.selectbox("Visit mode", VISIT_MODES, index=1)
month = c3.selectbox("Month", data.MONTHS, index=6, key="rm_month")
m = data.master()
year = c4.number_input("Year", int(m.VisitYear.min()), int(m.VisitYear.max()) + 3, int(m.VisitYear.max()), key="rm_year")

if st.button("Predict rating", type="primary"):
    st.session_state["rm_go"] = True
if st.session_state.get("rm_go"):
    a_row = visited[visited.Attraction == att_name].iloc[0]
    pred = float(data.predict_ratings(loc, [int(a_row.AttractionId)], year, data.MONTHS.index(month) + 1, mode)[0])
    diff = pred - a_row.AvgRating
    rating_meter(pred, f"Expected rating from a {mode.lower()} traveller from {loc['Country']}",
                 f"The attraction's average is {a_row.AvgRating:.2f}, so this traveller is expected to rate it "
                 f"{abs(diff):.2f} {'higher' if diff >= 0 else 'lower'}.")

# ---------------- model comparison ----------------
st.markdown("## Model comparison")
t = pd.DataFrame(met["table"])
show_cols = ["Model", "Val_R2", "Val_RMSE", "Test_R2", "Test_MSE", "Test_RMSE", "Test_MAE", "TrainSeconds"]
st.dataframe(t[show_cols].style.format(precision=4).highlight_min(subset=["Test_RMSE", "Test_MSE", "Test_MAE"], color="#FCEFD2")
             .highlight_max(subset=["Test_R2"], color="#FCEFD2"), hide_index=True, width="stretch")
c1, c2 = st.columns(2)
best = met["best"]
for col, metric, title in [(c1, "Test_RMSE", "Test RMSE (lower is better)"), (c2, "Test_R2", "Test R² (higher is better)")]:
    d = t.sort_values(metric, ascending=metric == "Test_RMSE")
    with col:
        fig = go.Figure(go.Bar(x=d[metric], y=d.Model, orientation="h", text=d[metric].round(3),
                               marker_color=[charts.ACCENT if x == best else charts.SINGLE for x in d.Model]))
        fig.update_layout(yaxis_autorange="reversed")
        charts.show(fig, height=300, title=title)
base = t[t.Model.str.startswith("Baseline")].iloc[0]
b = t[t.Model == best].iloc[0]
explain(f"Six models trained on {data.metrics()['split_sizes']['train']:,} visits, chosen on the validation set and "
        f"scored on {data.metrics()['split_sizes']['test']:,} unseen visits. The highlighted bar ({best}) was selected.",
        f"{best} cuts the error from {base.Test_RMSE:.3f} (always predicting the average) to {b.Test_RMSE:.3f} stars and "
        f"explains {b.Test_R2:.0%} of the variation in ratings. Ratings cluster at 4–5, so the model's job is mainly "
        "to spot the visits likely to score lower.")

with st.expander("What the metrics mean"):
    st.markdown("- **R²**: share of the variation in ratings the model explains (1 = perfect, 0 = no better than the average).\n"
                "- **MSE**: average squared error; punishes big misses.\n"
                "- **RMSE**: square root of MSE, in stars. An RMSE of 0.7 means predictions are typically about 0.7 stars off.\n"
                "- **MAE**: average absolute error in stars; less sensitive to big misses than RMSE.")

# ---------------- diagnostics ----------------
st.markdown("## How well does it predict?")
avp = pd.DataFrame(met["actual_vs_pred"])
c1, c2 = st.columns(2)
with c1:
    fig = px.box(avp, x="Actual", y="Predicted", color_discrete_sequence=[charts.SINGLE], points=False)
    fig.add_scatter(x=[1, 5], y=[1, 5], mode="lines", line=dict(dash="dot", color=charts.ACCENT), name="perfect", showlegend=False)
    fig.update_layout(xaxis_dtick=1, xaxis_title="Actual rating", yaxis_title="Predicted rating")
    charts.show(fig, height=360, title="Predicted vs actual rating (test set)")
with c2:
    avp["Error"] = avp.Predicted - avp.Actual
    fig = px.histogram(avp, x="Error", nbins=40, color_discrete_sequence=[charts.SINGLE])
    fig.add_vline(x=0, line_dash="dot", line_color=charts.ACCENT)
    fig.update_layout(xaxis_title="Predicted − actual (stars)", yaxis_title="Visits")
    charts.show(fig, height=360, title="Prediction errors")
low = avp[avp.Actual <= 2].Predicted.mean()
high = avp[avp.Actual >= 4].Predicted.mean()
explain("Left: the spread of predictions for each true rating; the dotted line is a perfect prediction. Right: how "
        "far off predictions are.",
        f"Visits that really scored 1–2 get an average prediction of {low:.2f}, against {high:.2f} for visits that scored "
        "4–5. The model separates them, but it pulls extreme ratings towards the middle: rare unhappy visits are hard to "
        "foresee from location and timing alone.")

imp = pd.DataFrame(met["importance"]).sort_values("importance")
fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[charts.SINGLE])
fig.update_layout(xaxis_title="Increase in RMSE when the feature is shuffled", yaxis_title="")
charts.show(fig, height=440, title=f"What drives the prediction ({best}, permutation importance)")
top3 = ", ".join(imp.sort_values("importance", ascending=False).feature.head(3))
explain("How much worse the model gets when one feature's values are shuffled.",
        f"The strongest drivers are {top3}. Where these are rating-history features, improving the weakest attractions "
        "lifts expected satisfaction directly.")


# ---------------- corrective action view ----------------
@st.cache_data(show_spinner="Scoring every attraction for every travel party ...")
def expected_grid(n=4000):
    mm = data.master().sample(min(n, len(data.master())), random_state=1)
    mod = data.models()
    out = []
    for mode in VISIT_MODES:
        rows = mm.copy()
        rows["VisitModeId"] = data.mode_id_map()[mode]
        X = mod["enc"].transform(rows)
        p = np.clip(mod["reg"]["model"].predict(X[mod["reg"]["features"]]), 1, 5)
        out.append(pd.DataFrame({"Attraction": rows.Attraction.to_numpy(), "VisitMode": mode, "Pred": p}))
    g = pd.concat(out).groupby(["Attraction", "VisitMode"]).Pred.mean().unstack()[VISIT_MODES]
    return g.loc[g.mean(axis=1).sort_values().index]


st.markdown("## Where to take corrective action")
grid = expected_grid()
fig = px.imshow(grid.head(15), color_continuous_scale=charts.SEQUENTIAL, text_auto=".2f", aspect="auto")
fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_colorbar_title="Expected")
charts.show(fig, height=520, title="Lowest expected ratings: attraction × travel party (15 lowest attractions)")
explain("The model's expected rating if typical travellers visited each attraction with each travel party.",
        "Pale cells are combinations likely to disappoint. Fix the experience for that audience, or set "
        "expectations in listings before they book.")
