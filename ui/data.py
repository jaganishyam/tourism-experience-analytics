"""Cached loaders for the processed data, models and reports, plus prediction helpers."""
from __future__ import annotations

import calendar
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src.recommender import TourismRecommender

MONTHS = list(calendar.month_name)[1:]
REQUIRED = [C.MASTER_CSV, C.ATTRACTIONS_CSV, C.USER_PROFILES_CSV, C.METRICS_JSON, C.REGRESSOR_PATH,
            C.CLASSIFIER_PATH, C.ENCODER_PATH]


def _missing():
    return [p.relative_to(C.ROOT).as_posix() for p in REQUIRED if not p.exists()]


def _raw_files_present() -> bool:
    try:
        from src.data_prep import find_raw_files
        find_raw_files(C.RAW_DIR)
        return True
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def _build_outputs() -> bool:
    """Runs the full pipeline once per server start when only the raw files are deployed.
    cache_resource makes concurrent visitors wait for the same single run."""
    import run_pipeline
    run_pipeline.main(C.RAW_DIR)
    return True


def require_outputs():
    """Make sure the processed data and models exist; build them from data/raw/ if needed."""
    if not _missing():
        return
    if _raw_files_present():
        with st.status("First start: cleaning the data and training the models (about 2–3 minutes, only once) ...",
                       expanded=True) as status:
            st.write("Cleaning and joining the nine tables, training the regression, classification and "
                     "recommendation models, and segmenting travellers.")
            try:
                _build_outputs()
            except Exception as e:
                _build_outputs.clear()
                status.update(label="Building the data and models failed", state="error")
                st.error(f"The pipeline stopped with this error: {e}")
                st.stop()
            status.update(label="Data and models are ready", state="complete", expanded=False)
        st.cache_data.clear()
        if not _missing():
            st.rerun()
    st.warning("The processed data and trained models are not here yet, and the nine dataset files were not found "
               "in `data/raw/`. Add them there, or run `python run_pipeline.py` locally and upload the "
               "`data/processed/`, `models/` and `reports/` folders.")
    st.caption("Missing: " + ", ".join(_missing()))
    st.stop()


@st.cache_data(show_spinner=False)
def master() -> pd.DataFrame:
    return pd.read_csv(C.MASTER_CSV, parse_dates=["VisitDate"])


@st.cache_data(show_spinner=False)
def attractions() -> pd.DataFrame:
    return pd.read_csv(C.ATTRACTIONS_CSV)


@st.cache_data(show_spinner=False)
def profiles() -> pd.DataFrame:
    return pd.read_csv(C.USER_PROFILES_CSV)


@st.cache_data(show_spinner=False)
def geo() -> pd.DataFrame:
    return pd.read_csv(C.LOOKUP_DIR / "geo_hierarchy.csv")


@st.cache_data(show_spinner=False)
def lookup(name: str) -> pd.DataFrame:
    return pd.read_csv(C.LOOKUP_DIR / f"{name}.csv")


@st.cache_data(show_spinner=False)
def report(path_str: str) -> dict:
    from pathlib import Path
    p = Path(path_str)
    return json.loads(p.read_text()) if p.exists() else {}


def metrics() -> dict: return report(str(C.METRICS_JSON))
def cleaning() -> dict: return report(str(C.CLEANING_REPORT))
def insights() -> dict: return report(str(C.INSIGHTS_JSON))
def segments() -> dict: return report(str(C.SEGMENTS_JSON))


@st.cache_resource(show_spinner=False)
def models():
    return {"reg": joblib.load(C.REGRESSOR_PATH), "clf": joblib.load(C.CLASSIFIER_PATH),
            "enc": joblib.load(C.ENCODER_PATH)}


@st.cache_resource(show_spinner="Preparing the recommender ...")
def recommender() -> TourismRecommender:
    return TourismRecommender().fit(master(), attractions())


def sql_connection():
    return sqlite3.connect(f"file:{C.SQLITE_DB}?mode=ro", uri=True, check_same_thread=False)


# ----------------------------------------------------------------------------- location pickers
def location_picker(key: str, cols=None, default_country: str | None = None):
    """Cascading Continent -> Region -> Country -> City selectors. Returns ids and names."""
    g = geo()
    g = g[g.Continent != "Unknown"]
    cols = cols or st.columns(4)
    counts = master().groupby("UserContinent").size()
    conts = sorted(g.Continent.unique(), key=lambda c: -counts.get(c, 0))
    cont = cols[0].selectbox("Continent", conts, key=f"{key}_cont")
    g1 = g[g.Continent == cont]
    regs = sorted(g1.Region.unique())
    reg = cols[1].selectbox("Region", regs, key=f"{key}_reg")
    g2 = g1[g1.Region == reg]
    ctrs = sorted(g2.Country.unique())
    idx = ctrs.index(default_country) if default_country in ctrs else 0
    ctry = cols[2].selectbox("Country", ctrs, index=idx, key=f"{key}_ctry")
    g3 = g2[g2.Country == ctry]
    cities = sorted(g3.CityName.unique(), key=lambda c: (c == "Unknown", c))
    city = cols[3].selectbox("City", cities, key=f"{key}_city")
    row = g3[g3.CityName == city].iloc[0]
    return {"UserContinentId": int(row.ContinentId), "UserRegionId": int(row.RegionId),
            "UserCountryId": int(row.CountryId), "UserCityId": int(row.CityId),
            "Continent": cont, "Region": reg, "Country": ctry, "City": city}


# ----------------------------------------------------------------------------- predictions
def _rows(loc: dict, attraction_ids, year: int, month: int, mode_id: int | None = None, user_id: int = -1):
    a = attractions().set_index("AttractionId").loc[list(attraction_ids)]
    df = pd.DataFrame({
        "UserId": user_id, "UserContinentId": loc["UserContinentId"], "UserRegionId": loc["UserRegionId"],
        "UserCountryId": loc["UserCountryId"], "UserCityId": loc["UserCityId"],
        "AttractionId": a.index.astype(int), "AttractionTypeId": a.AttractionTypeId.astype(int).to_numpy(),
        "AttractionCityId": a.AttractionCityId.astype(int).to_numpy(), "VisitYear": int(year), "VisitMonth": int(month)})
    if mode_id is not None:
        df["VisitModeId"] = int(mode_id)
    return df


def predict_mode(loc: dict, attraction_ids, year: int, month: int, user_id: int = -1, weights=None) -> pd.Series:
    """Average class probabilities over the attractions considered (weighted by popularity)."""
    m = models()
    X = m["enc"].transform(_rows(loc, attraction_ids, year, month, user_id=user_id))
    proba = m["clf"]["model"].predict_proba(X[m["clf"]["features"]])
    w = np.ones(len(proba)) if weights is None else np.asarray(weights, float)
    p = (proba * w[:, None]).sum(axis=0) / w.sum()
    return pd.Series(p, index=m["clf"]["classes"]).sort_values(ascending=False)


def predict_ratings(loc: dict, attraction_ids, year: int, month: int, mode: str, user_id: int = -1) -> np.ndarray:
    m = models()
    mode_id = mode_id_map()[mode]
    X = m["enc"].transform(_rows(loc, attraction_ids, year, month, mode_id, user_id=user_id))
    return np.clip(m["reg"]["model"].predict(X[m["reg"]["features"]]), 1, 5)


@st.cache_data(show_spinner=False)
def mode_id_map() -> dict:
    lk = lookup("mode")
    return dict(zip(lk.VisitMode, lk.VisitModeId.astype(int)))


def user_location(user_id: int) -> dict | None:
    m = master()
    r = m[m.UserId == user_id]
    if r.empty:
        return None
    r = r.iloc[0]
    return {"UserContinentId": int(r.UserContinentId), "UserRegionId": int(r.UserRegionId),
            "UserCountryId": int(r.UserCountryId), "UserCityId": int(r.UserCityId),
            "Continent": r.UserContinent, "Region": r.UserRegion, "Country": r.UserCountry, "City": r.UserCity}
