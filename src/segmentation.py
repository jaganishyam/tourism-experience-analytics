"""
Customer segmentation: group travellers by travel behaviour with K-Means so that
promotions can be targeted per segment (business use case 3).
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C

SEG_FEATURES = ["LogVisits", "AvgRating", "RatingStd", "DistinctTypes", *[f"Share_{m}" for m in C.VISIT_MODES]]

PROMOTIONS = {
    "Business": "Weekday city passes, convention-centre tie-ups and half-day tours that fit around meetings",
    "Couples": "Sunset temple visits, spa and dinner bundles, and honeymoon packages",
    "Family": "Family tickets for water parks and wildlife sites, with hotel transfers included",
    "Friends": "Group discounts on volcano treks, beach clubs and adventure activities",
    "Solo": "Small-group guided tours, hostel partnerships and flexible single-entry tickets",
}


def _features(profiles: pd.DataFrame) -> pd.DataFrame:
    X = profiles.copy()
    X["LogVisits"] = np.log1p(X["Visits"])
    return X[SEG_FEATURES].fillna(0)


def _name(seg: pd.Series, overall_rating: float) -> str:
    mode = seg["DominantMode"]
    parts = []
    if seg["AvgVisits"] >= 1.6:
        parts.append("Repeat")
    if seg["AvgRating"] >= overall_rating + 0.15:
        parts.append("delighted")
    elif seg["AvgRating"] <= overall_rating - 0.2:
        parts.append("hard-to-please")
    if seg["ModePurity"] < 0.55:
        return " ".join(parts + ["mixed-style travellers"]).capitalize()
    label = {"Business": "business travellers", "Couples": "couples", "Family": "family travellers",
             "Friends": "friend groups", "Solo": "solo travellers"}[mode]
    return " ".join(parts + [label]).capitalize()


def run(profiles: pd.DataFrame, k_range=range(3, 9)) -> tuple[pd.DataFrame, dict]:
    X = _features(profiles)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    rng = np.random.default_rng(C.RANDOM_STATE)
    sample = rng.choice(len(Xs), min(3000, len(Xs)), replace=False)  # 3k keeps the distance matrix small

    scores, inertia = {}, {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(Xs)
        scores[k] = float(silhouette_score(Xs[sample], km.labels_[sample]))
        inertia[k] = float(km.inertia_)
    best_k = max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=C.RANDOM_STATE).fit(Xs)

    prof = profiles.copy()
    prof["SegmentId"] = km.labels_
    overall = float(prof.AvgRating.mean())
    rows = []
    for sid, g in prof.groupby("SegmentId"):
        shares = g[[f"Share_{m}" for m in C.VISIT_MODES]].mean()
        dom = shares.idxmax().replace("Share_", "")
        rows.append({"SegmentId": int(sid), "Travellers": int(len(g)), "Share": round(len(g) / len(prof), 4),
                     "AvgVisits": round(float(g.Visits.mean()), 2), "AvgRating": round(float(g.AvgRating.mean()), 3),
                     "DistinctTypes": round(float(g.DistinctTypes.mean()), 2), "DominantMode": dom,
                     "ModePurity": round(float(shares.max()), 3),
                     **{f"Share_{m}": round(float(shares[f'Share_{m}']), 3) for m in C.VISIT_MODES},
                     "TopContinent": g.UserContinent.mode().iat[0], "TopFavouriteType": g.FavouriteType.mode().iat[0]})
    seg = pd.DataFrame(rows)
    seg["Segment"] = seg.apply(_name, axis=1, overall_rating=overall)
    # make names unique if two clusters share a description
    dup = seg.duplicated("Segment", keep=False)
    seg.loc[dup, "Segment"] = seg.loc[dup].apply(lambda r: f"{r.Segment}, {r.TopFavouriteType.lower()} fans", axis=1)
    dup = seg.duplicated("Segment", keep=False)
    seg.loc[dup, "Segment"] = seg.loc[dup].apply(lambda r: f"{r.Segment}, rated {r.AvgRating:.2f}", axis=1)
    dup = seg.duplicated("Segment", keep=False)
    seg.loc[dup, "Segment"] = seg.loc[dup].apply(lambda r: f"{r.Segment} #{r.SegmentId + 1}", axis=1)
    seg["Promotion"] = seg.apply(
        lambda r: PROMOTIONS[r.DominantMode]
        + ("; add loyalty rewards for return trips" if r.AvgVisits >= 1.6 else "")
        + ("; follow up on service quality" if r.AvgRating <= overall - 0.2 else ""), axis=1)

    prof = prof.merge(seg[["SegmentId", "Segment"]], on="SegmentId", how="left")
    joblib.dump({"scaler": scaler, "kmeans": km, "features": SEG_FEATURES,
                 "names": dict(zip(seg.SegmentId, seg.Segment))}, C.SEGMENTER_PATH, compress=3)
    summary = {"best_k": int(best_k), "silhouette": scores, "inertia": inertia,
               "overall_avg_rating": round(overall, 3), "segments": seg.sort_values("Travellers", ascending=False).to_dict("records")}
    return prof, summary
