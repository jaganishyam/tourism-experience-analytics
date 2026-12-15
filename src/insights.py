"""
Turns the cleaned data and model results into plain-language, stakeholder-focused
findings. Every number is computed from the data, never typed in by hand.
"""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def statistical_tests(m: pd.DataFrame) -> list[dict]:
    """Tests that back the EDA claims with evidence rather than eyeballing."""
    out = []
    ct = pd.crosstab(m.UserContinent, m.VisitMode)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
    out.append({"test": "Chi-square: VisitMode vs traveller continent", "statistic": round(float(chi2), 2),
                "p_value": float(p), "effect": f"Cramer's V = {cramers_v:.3f}",
                "reading": "Visit mode depends on where travellers come from" if p < 0.05 else
                           "No evidence that visit mode depends on continent"})

    groups = [g.Rating.to_numpy() for _, g in m.groupby("VisitMode")]
    h, p = stats.kruskal(*groups)
    out.append({"test": "Kruskal-Wallis: Rating across visit modes", "statistic": round(float(h), 2),
                "p_value": float(p), "effect": f"{len(groups)} groups",
                "reading": "Satisfaction differs between visit modes" if p < 0.05 else
                           "Satisfaction is similar across visit modes"})

    groups = [g.Rating.to_numpy() for _, g in m.groupby("AttractionType") if len(g) >= 20]
    h, p = stats.kruskal(*groups)
    out.append({"test": "Kruskal-Wallis: Rating across attraction types", "statistic": round(float(h), 2),
                "p_value": float(p), "effect": f"{len(groups)} types",
                "reading": "Some attraction types are rated clearly higher than others" if p < 0.05 else
                           "Attraction types are rated similarly"})

    yearly = m.groupby("VisitYear").Rating.mean()
    if len(yearly) >= 3:
        rho, p = stats.spearmanr(yearly.index, yearly.values)
        out.append({"test": "Spearman: average rating vs year", "statistic": round(float(rho), 3),
                    "p_value": float(p), "effect": f"rho = {rho:.3f}",
                    "reading": ("Ratings trend upward over the years" if rho > 0 else "Ratings trend downward over the years")
                    if p < 0.05 else "No significant trend in ratings over the years"})
    return out


def build(m: pd.DataFrame, attractions: pd.DataFrame, metrics: dict, seg_summary: dict) -> dict:
    ins = []
    a = attractions[attractions.Visits.fillna(0) > 0].copy()
    min_n = max(30, int(a.Visits.median() * 0.2))
    rated = a[a.Visits >= min_n]

    top = a.sort_values("Visits", ascending=False).iloc[0]
    share_top5 = a.nlargest(5, "Visits").Visits.sum() / a.Visits.sum()
    ins.append({"use_case": "Tourism analytics", "title": "Demand is concentrated in a few hotspots",
                "finding": f"{top.Attraction} is the busiest attraction ({int(top.Visits):,} visits). The top 5 attractions "
                           f"take {share_top5:.0%} of all visits.",
                "action": "Manage crowding and queues at the hotspots, and cross-promote quieter nearby sites to spread demand."})

    best = rated.sort_values("AvgRating", ascending=False).iloc[0]
    worst = rated.sort_values("AvgRating").iloc[0]
    ins.append({"use_case": "Tourism analytics", "title": "Biggest gap in satisfaction",
                "finding": f"{best.Attraction} is the best-rated attraction ({best.AvgRating:.2f}/5); "
                           f"{worst.Attraction} is the lowest ({worst.AvgRating:.2f}/5) among sites with at least {min_n} visits.",
                "action": f"Audit the visitor experience at {worst.Attraction} (facilities, guides, expectations in listings) "
                          f"and borrow what works at {best.Attraction}."})

    by_type = m.groupby("AttractionType").Rating.agg(["mean", "size"]).query("size >= 30").sort_values("mean")
    ins.append({"use_case": "Tourism analytics", "title": "Attraction types travellers enjoy most",
                "finding": f"{by_type.index[-1]} score highest on average ({by_type['mean'].iat[-1]:.2f}); "
                           f"{by_type.index[0]} score lowest ({by_type['mean'].iat[0]:.2f}).",
                "action": f"Feature {by_type.index[-1].lower()} prominently in itineraries; set clearer expectations "
                          f"for {by_type.index[0].lower()}."})

    monthly = m.groupby("VisitMonth").size()
    peak = monthly.nlargest(3).index.tolist()
    low = monthly.idxmin()
    ins.append({"use_case": "Tourism analytics", "title": "Seasonal peaks",
                "finding": f"The busiest months are {', '.join(calendar.month_name[x] for x in sorted(peak))}; "
                           f"{calendar.month_name[low]} is the quietest.",
                "action": f"Staff up and price dynamically in peak months; run off-season offers in {calendar.month_name[low]}."})

    modes = m.VisitMode.value_counts(normalize=True)
    cont_mode = pd.crosstab(m.UserContinent, m.VisitMode, normalize="index")
    cont_mode = cont_mode[cont_mode.index != "Unknown"]
    big_cont = m.UserContinent[m.UserContinent != "Unknown"].value_counts().index[:3]
    pairs = [f"{c}: {cont_mode.loc[c].idxmax()} ({cont_mode.loc[c].max():.0%})" for c in big_cont]
    ins.append({"use_case": "Customer segmentation", "title": "Who travels with whom",
                "finding": f"{modes.index[0]} trips are the most common ({modes.iat[0]:.0%}). Leading mode by source continent: "
                           + "; ".join(pairs) + ".",
                "action": "Tailor campaign creative and packages by source market rather than using one global message."})

    mode_rating = m.groupby("VisitMode").Rating.mean().sort_values()
    ins.append({"use_case": "Personalised recommendations", "title": "Satisfaction by travel party",
                "finding": f"{mode_rating.index[-1]} travellers are the happiest ({mode_rating.iat[-1]:.2f}); "
                           f"{mode_rating.index[0]} travellers rate lowest ({mode_rating.iat[0]:.2f}).",
                "action": f"Build recommendations and service add-ons aimed at {mode_rating.index[0].lower()} travellers' needs."})

    countries = m.UserCountry[m.UserCountry != "Unknown"].value_counts()
    ins.append({"use_case": "Tourism analytics", "title": "Top source markets",
                "finding": f"The top source countries are {', '.join(countries.index[:5])}, together "
                           f"{countries.iloc[:5].sum() / len(m):.0%} of visits.",
                "action": "Focus paid acquisition and local-language content on these markets first."})

    yearly = m.groupby("VisitYear").size()
    if len(yearly) >= 3:
        peak_year = int(yearly.idxmax())
        last, prev = yearly.index[-1], yearly.index[-2]
        chg = yearly.iat[-1] / yearly.iat[-2] - 1
        ins.append({"use_case": "Tourism analytics", "title": "Volume trend",
                    "finding": f"Recorded visits peaked in {peak_year} ({int(yearly.max()):,}). From {prev} to {last} "
                               f"volume changed by {chg:+.0%}.",
                    "action": "Track recovery against the peak year and plan capacity around the trend, not a single season."})

    users = m.groupby("UserId").size()
    repeat = (users > 1).mean()
    ins.append({"use_case": "Customer retention", "title": "Repeat travellers",
                "finding": f"{repeat:.0%} of travellers have more than one recorded visit; the rest appear once.",
                "action": "Use personalised recommendations after each visit to turn one-time visitors into repeat ones."})

    clf = metrics.get("classification", {})
    if clf:
        t = pd.DataFrame(clf["table"])
        best_row = t[t.Model == clf["best"]].iloc[0]
        base = t[t.Model.str.startswith("Baseline")].iloc[0]
        ins.append({"use_case": "Customer segmentation", "title": "Predicting the travel party",
                    "finding": f"{clf['best']} predicts visit mode with {best_row.Test_Accuracy:.0%} accuracy "
                               f"(weighted F1 {best_row.Test_F1_w:.2f}) versus {base.Test_Accuracy:.0%} by always guessing "
                               "the most common mode.",
                    "action": "Use the predicted mode to choose which package to show first; keep a human-chosen default "
                              "where the model's confidence is low."})
    rec = metrics.get("recommendation", {})
    if rec:
        r = pd.DataFrame(rec["ranking"]).set_index("Approach")
        k = rec["k"]
        best_name = r[f"HitRate@{k}"].idxmax()
        ins.append({"use_case": "Personalised recommendations", "title": "Recommendation quality",
                    "finding": f"{best_name} places a hidden real visit in the top {k} "
                               f"{r.loc[best_name, f'HitRate@{k}']:.0%} of the time (MAP@{k} {r.loc[best_name, f'MAP@{k}']:.2f}).",
                    "action": "Show the top recommendations on trip pages and in post-visit emails, and A/B test against "
                              "a popularity list."})
    if seg_summary:
        segs = seg_summary["segments"]
        biggest = segs[0]
        ins.append({"use_case": "Customer segmentation", "title": "Largest traveller segment",
                    "finding": f"'{biggest['Segment']}' is the largest segment ({biggest['Share']:.0%} of travellers, "
                               f"average rating {biggest['AvgRating']:.2f}).",
                    "action": biggest["Promotion"] + "."})
    return {"insights": ins, "tests": statistical_tests(m)}
