"""
Leakage-safe history features for the models.

Features such as "the attraction's previous average rating" or "the user's previous
visit modes" are computed from *other* rows only:
  * training rows get out-of-fold values (5-fold), so a row never sees its own label;
  * validation / test / app inputs get values fitted on the full training set.
Means are smoothed towards the global mean so rarely-seen groups are not over-trusted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import config as C

MODE_IDS = {"Business": 1, "Couples": 2, "Family": 3, "Friends": 4, "Solo": 5}

BASE_FEATURES = ["UserContinentId", "UserRegionId", "UserCountryId", "UserCityId",
                 "AttractionId", "AttractionTypeId", "AttractionCityId",
                 "VisitYear", "VisitMonth", "MonthSin", "MonthCos", "IsDrySeason"]

CLASSIFIER_FEATURES = BASE_FEATURES + [
    "AttrVisitCount", "AttrAvgRating",
    *[f"AttrShare_{m}" for m in C.VISIT_MODES],
    *[f"UserHistShare_{m}" for m in C.VISIT_MODES],
    *[f"CountryShare_{m}" for m in C.VISIT_MODES],
    *[f"ContinentShare_{m}" for m in C.VISIT_MODES],
    "UserHistVisits", "UserHasHistory", "UserHistAvgRating",
]

REGRESSOR_FEATURES = BASE_FEATURES + [
    "VisitModeId",
    "AttrVisitCount", "AttrAvgRating", "AttrModeAvgRating", "TypeAvgRating",
    "CountryAvgRating", "UserHistAvgRating", "UserHistVisits", "UserHasHistory",
]

# low-cardinality columns one-hot encoded for linear models (trees use the raw ids)
LINEAR_CATEGORICAL = ["UserContinentId", "AttractionTypeId", "VisitMonth"]
LINEAR_CATEGORICAL_REG = LINEAR_CATEGORICAL + ["VisitModeId"]


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["MonthSin"] = np.sin(2 * np.pi * df.VisitMonth / 12)
    df["MonthCos"] = np.cos(2 * np.pi * df.VisitMonth / 12)
    df["IsDrySeason"] = df.VisitMonth.isin(C.DRY_SEASON_MONTHS).astype(int)
    return df


def _smoothed_mean(df, keys, col, prior, weight=10.0, name=None):
    g = df.groupby(keys)[col].agg(["sum", "count"])
    out = ((g["sum"] + weight * prior) / (g["count"] + weight)).rename(name or f"{col}_mean")
    return out


def _mode_shares(df, key, prefix, prior: pd.Series, weight=5.0):
    counts = pd.crosstab(df[key], df["VisitMode"]).reindex(columns=C.VISIT_MODES, fill_value=0)
    n = counts.sum(axis=1)
    shares = (counts.add(weight * prior, axis=1)).div(n + weight, axis=0)
    shares.columns = [f"{prefix}_{m}" for m in C.VISIT_MODES]
    return shares


class HistoryEncoder:
    """Fits group statistics on a set of visits and maps them onto any rows."""

    def fit(self, df: pd.DataFrame) -> "HistoryEncoder":
        self.global_rating = float(df.Rating.mean())
        self.global_shares = df.VisitMode.value_counts(normalize=True).reindex(C.VISIT_MODES, fill_value=0)
        g = self.global_rating
        self.attr_count = df.groupby("AttractionId").size().rename("AttrVisitCount")
        self.attr_rating = _smoothed_mean(df, "AttractionId", "Rating", g, name="AttrAvgRating")
        self.attr_mode_rating = _smoothed_mean(df, ["AttractionId", "VisitModeId"], "Rating", g, name="AttrModeAvgRating")
        self.type_rating = _smoothed_mean(df, "AttractionTypeId", "Rating", g, name="TypeAvgRating")
        self.country_rating = _smoothed_mean(df, "UserCountryId", "Rating", g, name="CountryAvgRating")
        self.attr_shares = _mode_shares(df, "AttractionId", "AttrShare", self.global_shares)
        self.country_shares = _mode_shares(df, "UserCountryId", "CountryShare", self.global_shares)
        self.continent_shares = _mode_shares(df, "UserContinentId", "ContinentShare", self.global_shares)
        # user history: raw (unsmoothed) counts, with smoothing applied at transform time
        self.user_counts = pd.crosstab(df.UserId, df.VisitMode).reindex(columns=C.VISIT_MODES, fill_value=0)
        self.user_rating_sum = df.groupby("UserId").Rating.sum()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = add_calendar(df)
        out = out.join(self.attr_count, on="AttractionId")
        out["AttrVisitCount"] = out["AttrVisitCount"].fillna(0)
        out = out.join(self.attr_rating, on="AttractionId")
        if "VisitModeId" in out:
            out = out.join(self.attr_mode_rating, on=["AttractionId", "VisitModeId"])
        else:
            out["AttrModeAvgRating"] = np.nan
        out = out.join(self.type_rating, on="AttractionTypeId")
        out = out.join(self.country_rating, on="UserCountryId")
        for c in ["AttrAvgRating", "AttrModeAvgRating", "TypeAvgRating", "CountryAvgRating"]:
            out[c] = out[c].fillna(out.get("AttrAvgRating", self.global_rating)).fillna(self.global_rating)

        for table, prefix in [(self.attr_shares, "AttrShare"), (self.country_shares, "CountryShare"),
                              (self.continent_shares, "ContinentShare")]:
            key = {"AttrShare": "AttractionId", "CountryShare": "UserCountryId",
                   "ContinentShare": "UserContinentId"}[prefix]
            out = out.join(table, on=key)
            for m in C.VISIT_MODES:
                out[f"{prefix}_{m}"] = out[f"{prefix}_{m}"].fillna(self.global_shares[m])

        uc = self.user_counts.reindex(out.UserId).fillna(0).to_numpy()
        n = uc.sum(axis=1)
        prior = self.global_shares.to_numpy()
        shares = (uc + 2.0 * prior) / (n[:, None] + 2.0)
        for i, m in enumerate(C.VISIT_MODES):
            out[f"UserHistShare_{m}"] = shares[:, i]
        rsum = self.user_rating_sum.reindex(out.UserId).fillna(0).to_numpy()
        out["UserHistVisits"] = n
        out["UserHasHistory"] = (n > 0).astype(int)
        out["UserHistAvgRating"] = (rsum + 3.0 * self.global_rating) / (n + 3.0)
        return out

    # ---- convenience for the app: a brand-new traveller has no history ----
    def transform_new(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        rows["UserId"] = -1
        return self.transform(rows)


def out_of_fold(train: pd.DataFrame, n_splits: int = 5, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    """History features for training rows, each computed without the row's own fold."""
    parts = []
    for fit_idx, app_idx in KFold(n_splits, shuffle=True, random_state=seed).split(train):
        enc = HistoryEncoder().fit(train.iloc[fit_idx])
        parts.append(enc.transform(train.iloc[app_idx]))
    return pd.concat(parts).loc[train.index]
