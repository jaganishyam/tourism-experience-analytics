"""Writes reports/Project_Report.md from the pipeline outputs, so every number matches the run."""
from __future__ import annotations

from datetime import date

import pandas as pd

from . import config as C


def _md(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).to_numpy()]
    return "\n".join([head, sep, *rows])


def write(master: pd.DataFrame, cleaning: dict, metrics: dict, seg: dict, insights: dict):
    reg, clf, rec = metrics["regression"], metrics["classification"], metrics["recommendation"]
    reg_t = pd.DataFrame(reg["table"])[["Model", "Test_R2", "Test_MSE", "Test_RMSE", "Test_MAE"]]
    clf_t = pd.DataFrame(clf["table"])[["Model", "Test_Accuracy", "Test_Precision_w", "Test_Recall_w",
                                        "Test_F1_w", "Test_F1_macro"]]
    steps = pd.DataFrame(cleaning["steps"])[["table", "step", "detail", "rows_affected"]]
    steps.columns = ["Table", "Step", "What was done", "Rows affected"]
    segs = pd.DataFrame(seg["segments"])[["Segment", "Travellers", "Share", "AvgVisits", "AvgRating", "DominantMode", "Promotion"]]
    segs["Share"] = segs["Share"].map("{:.0%}".format)
    tests = pd.DataFrame(insights["tests"])[["test", "statistic", "p_value", "effect", "reading"]]
    tests["p_value"] = tests["p_value"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}")
    fin = cleaning["final"]

    lines = [
        "# Tourism Experience Analytics: Project Report",
        f"*Classification, prediction and recommendation for tourist attractions. Generated {date.today():%d %B %Y}.*",
        "",
        "## 1. Problem and approach",
        "Travel platforms want to personalise suggestions, anticipate satisfaction and understand who their "
        "travellers are. This project uses visit records (who visited which attraction, when, with whom, and how "
        "they rated it) to deliver three models and an interactive Streamlit application:",
        "",
        "- **Regression**: predict the rating (1–5) a traveller will give an attraction.",
        "- **Classification**: predict the visit mode (Business, Couples, Family, Friends, Solo).",
        "- **Recommendation**: rank attractions a traveller is likely to enjoy (collaborative, content-based, hybrid).",
        "",
        "Workflow: data preparation → EDA and statistical tests → feature engineering → train / validate / test "
        f"({metrics['split_sizes']['train']:,} / {metrics['split_sizes']['validation']:,} / "
        f"{metrics['split_sizes']['test']:,} visits, stratified by visit mode) → evaluation → insights → deployment.",
        "",
        "## 2. Data preparation",
        f"Nine tables were joined into one consolidated dataset of **{fin['transactions']:,} visits** by "
        f"**{fin['users_with_visits']:,} travellers** to **{fin['attractions']} attractions**, covering "
        f"{fin['years'][0]}–{fin['years'][1]}.",
        "",
        _md(steps),
        "",
        "**Preprocessing and feature engineering**",
        "",
        "- Categorical codes (VisitMode, Continent, Country, AttractionType) are one-hot encoded for linear models; "
        "tree models use the integer codes directly.",
        "- User-level aggregates: visit count, average rating, average rating per visit mode, share of trips per visit "
        "mode, number of attraction types explored (`data/processed/user_profiles.csv`).",
        "- Attraction-level aggregates: popularity, average rating, visit-mode mix, visitor-continent mix.",
        "- Leakage control: history features used by the models (e.g. an attraction's previous average rating, a "
        "traveller's previous visit modes) are computed out-of-fold on the training data, so no row sees its own label.",
        "- Calendar features: month as sine/cosine, Indonesia's dry vs wet season; `Rating_scaled` is the min-max "
        "normalised rating; numeric model inputs are standardised for linear models.",
        "",
        "## 3. Key findings",
        "",
    ]
    for i in insights["insights"]:
        lines.append(f"- **{i['title']}** ({i['use_case']}). {i['finding']} *Action:* {i['action']}")
    lines += ["", "**Statistical evidence**", "", _md(tests), "",
              "## 4. Model performance (held-out test set)", "",
              f"### Regression: predicting the rating (best on validation: **{reg['best']}**)", "", _md(reg_t), "",
              f"### Classification: predicting the visit mode (best on validation: **{clf['best']}**)", "", _md(clf_t), "",
              "Per-class results for the selected classifier:", ""]
    rep = pd.DataFrame(clf["report"]).T.loc[C.VISIT_MODES, ["precision", "recall", "f1-score", "support"]].reset_index()
    rep.columns = ["Visit mode", "Precision", "Recall", "F1", "Support"]
    rep["Support"] = rep["Support"].astype(int)
    lines += [_md(rep), "",
              f"### Recommendation (leave-one-out on {rec['users_evaluated']:,} travellers, K = {rec['k']})", "",
              _md(pd.DataFrame(rec["ranking"])), "", "Rating prediction accuracy of the collaborative models:", "",
              _md(pd.DataFrame(rec["rating"])), "",
              f"Hybrid weights (collaborative, content, popularity) were tuned on a separate half of the held-out "
              f"travellers: {tuple(rec['hybrid_weights'])}.", "",
              f"## 5. Traveller segments (K-Means, k = {seg['best_k']} chosen by silhouette score)", "",
              _md(segs, "{:.2f}"), "",
              "## 6. Application",
              "The Streamlit app lets a traveller enter their location, travel month and preferences and returns the "
              "predicted visit mode, a ranked list of recommended attractions with an expected rating for each, and "
              "dashboards for popular attractions, top regions and traveller segments. It also documents the data "
              "cleaning, the EDA, SQL analysis and the model comparison.", "",
              "## 7. Limitations and next steps",
              "- Most travellers have one or two recorded visits, which limits collaborative filtering; popularity "
              "remains a strong baseline and the hybrid keeps it as one ingredient.",
              "- Ratings are concentrated at 4–5, so rating prediction mostly separates satisfied from very satisfied "
              "visitors; collecting review text would add signal.",
              "- Attraction coordinates are not in the data; adding them would enable distance-aware itineraries.",
              "- Next: time-based validation (train on earlier years, test on later ones) and an A/B test of the "
              "recommendations against the current popularity list."]
    C.REPORT_MD.write_text("\n".join(lines))


def update_readme(cleaning: dict, metrics: dict, seg: dict):
    """Replaces the block between the RESULTS markers in README.md with this run's headline numbers."""
    readme = C.ROOT / "README.md"
    if not readme.exists():
        return
    text = readme.read_text()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if start not in text or end not in text:
        return
    reg, clf, rec = metrics["regression"], metrics["classification"], metrics["recommendation"]
    r = pd.DataFrame(reg["table"]).set_index("Model")
    c = pd.DataFrame(clf["table"]).set_index("Model")
    k = rec["k"]
    rk = pd.DataFrame(rec["ranking"]).set_index("Approach")
    best_rec = rk[f"MAP@{k}"].idxmax()
    rb, cb = r.loc[reg["best"]], c.loc[clf["best"]]
    rbase = r[r.index.str.startswith("Baseline")].iloc[0]
    cbase = c[c.index.str.startswith("Baseline")].iloc[0]
    pop = rk.loc["Popularity baseline"] if "Popularity baseline" in rk.index else None
    fin = cleaning["final"]
    rows = [
        "| Task | Selected model | Test result | Baseline |",
        "| --- | --- | --- | --- |",
        f"| Rating (regression) | {reg['best']} | R² {rb.Test_R2:.3f}, RMSE {rb.Test_RMSE:.3f}, MAE {rb.Test_MAE:.3f} "
        f"| RMSE {rbase.Test_RMSE:.3f} (mean rating) |",
        f"| Visit mode (classification) | {clf['best']} | Accuracy {cb.Test_Accuracy:.1%}, weighted F1 {cb.Test_F1_w:.3f} "
        f"| Accuracy {cbase.Test_Accuracy:.1%} (most frequent) |",
        f"| Recommendation | {best_rec} | HitRate@{k} {rk.loc[best_rec, f'HitRate@{k}']:.1%}, MAP@{k} "
        f"{rk.loc[best_rec, f'MAP@{k}']:.3f} | "
        + (f"HitRate@{k} {pop[f'HitRate@{k}']:.1%} (popularity) |" if pop is not None else "- |"),
        f"| Segmentation | K-Means, k = {seg['best_k']} | silhouette {max(seg['silhouette'].values()):.2f} | - |",
    ]
    body = (f"Trained on **{fin['transactions']:,} cleaned visits** by **{fin['users_with_visits']:,} travellers** to "
            f"**{fin['attractions']} attractions** ({fin['years'][0]}–{fin['years'][1]}).\n\n" + "\n".join(rows))
    new = text[: text.index(start) + len(start)] + "\n" + body + "\n" + text[text.index(end):]
    readme.write_text(new)
