"""
Data preparation: load the nine raw tables, clean them, resolve inconsistencies,
join them into one consolidated dataset and engineer analysis-ready features.

Every cleaning action is logged so the app and the report can show exactly
what changed and why.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

# --------------------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------------------
# keyword in file name -> logical table name (checked in this order)
FILE_KEYWORDS = [
    ("transaction", "transaction"),
    ("updated_item", "item"),
    ("item", "item"),
    ("continent", "continent"),
    ("country", "country"),
    ("region", "region"),
    ("city", "city"),
    ("mode", "mode"),
    ("type", "type"),
    ("user", "user"),
]

EXPECTED_COLUMNS = {
    "transaction": ["TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitMode", "AttractionId", "Rating"],
    "user": ["UserId", "ContinentId", "RegionId", "CountryId", "CityId"],
    "city": ["CityId", "CityName", "CountryId"],
    "type": ["AttractionTypeId", "AttractionType"],
    "mode": ["VisitModeId", "VisitMode"],
    "continent": ["ContinentId", "Continent"],
    "country": ["CountryId", "Country", "RegionId"],
    "region": ["RegionId", "Region", "ContinentId"],
    "item": ["AttractionId", "AttractionCityId", "AttractionTypeId", "Attraction", "AttractionAddress"],
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


def _standardise_columns(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Match columns to the documented names regardless of case/spacing (e.g. 'Visit Mode Id')."""
    lookup = {_norm(c): c for c in EXPECTED_COLUMNS[table]}
    df = df.rename(columns={c: lookup.get(_norm(c), str(c).strip()) for c in df.columns})
    missing = [c for c in EXPECTED_COLUMNS[table] if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: expected columns {missing} were not found (got {list(df.columns)})")
    return df


def find_raw_files(raw_dir: Path = C.RAW_DIR) -> dict[str, Path]:
    files = [p for p in raw_dir.iterdir() if p.suffix.lower() in {".xlsx", ".xls", ".csv"}]
    found: dict[str, Path] = {}
    for kw, table in FILE_KEYWORDS:
        if table in found:
            continue
        for p in sorted(files):
            if kw in p.stem.lower().replace(" ", "_") and p not in found.values():
                found[table] = p
                break
    missing = [t for t in EXPECTED_COLUMNS if t not in found]
    if missing:
        raise FileNotFoundError(
            f"Could not find raw files for: {missing}. Put the 9 dataset files in {raw_dir}"
        )
    return found


def load_raw(raw_dir: Path = C.RAW_DIR) -> dict[str, pd.DataFrame]:
    tables = {}
    for table, path in find_raw_files(raw_dir).items():
        df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
        tables[table] = _standardise_columns(df, table)
    return tables


# --------------------------------------------------------------------------------------
# 2. Cleaning helpers
# --------------------------------------------------------------------------------------
class CleaningLog:
    def __init__(self):
        self.steps: list[dict] = []

    def add(self, table: str, step: str, detail: str, rows: int = 0):
        self.steps.append({"table": table, "step": step, "detail": detail, "rows_affected": int(rows)})


def _clean_text(s: pd.Series) -> pd.Series:
    """Trim, collapse inner spaces and title-case; placeholders become NaN."""
    out = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    out = out.mask(out.isin(["-", "", "nan", "None", "NULL"]))
    return out


def _smart_title(s: pd.Series) -> pd.Series:
    # Title-case only values that are fully upper or lower case, so 'McLean' stays intact
    def fix(v):
        if pd.isna(v):
            return v
        return v.title() if (v.isupper() or v.islower()) else v
    return s.map(fix).astype("string")


def _to_int(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


# --------------------------------------------------------------------------------------
# 3. Clean each table
# --------------------------------------------------------------------------------------
def clean_lookups(t: dict[str, pd.DataFrame], log: CleaningLog) -> dict[str, pd.DataFrame]:
    out = {}
    simple = {
        "continent": ("ContinentId", "Continent"),
        "type": ("AttractionTypeId", "AttractionType"),
        "mode": ("VisitModeId", "VisitMode"),
    }
    for name, (id_col, txt_col) in simple.items():
        df = t[name][[id_col, txt_col]].copy()
        df[id_col] = _to_int(df[id_col])
        df[txt_col] = _clean_text(df[txt_col])
        before = len(df)
        df = df.dropna(subset=[id_col]).drop_duplicates(subset=[id_col])
        placeholders = int(df[txt_col].isna().sum())
        df[txt_col] = df[txt_col].fillna("Unknown")
        if name == "mode":
            df[txt_col] = _smart_title(df[txt_col])
        log.add(name, "Standardise labels", f"Trimmed text, '-' placeholders labelled 'Unknown' ({placeholders})",
                before - len(df) + placeholders)
        out[name] = df.reset_index(drop=True)

    region = t["region"][["RegionId", "Region", "ContinentId"]].copy()
    region[["RegionId", "ContinentId"]] = region[["RegionId", "ContinentId"]].apply(_to_int)
    region["Region"] = _clean_text(region["Region"]).fillna("Unknown")
    region = region.dropna(subset=["RegionId"]).drop_duplicates("RegionId")
    out["region"] = region.reset_index(drop=True)

    country = t["country"][["CountryId", "Country", "RegionId"]].copy()
    country[["CountryId", "RegionId"]] = country[["CountryId", "RegionId"]].apply(_to_int)
    country["Country"] = _clean_text(country["Country"]).fillna("Unknown")
    country = country.dropna(subset=["CountryId"]).drop_duplicates("CountryId")
    out["country"] = country.reset_index(drop=True)

    city = t["city"][["CityId", "CityName", "CountryId"]].copy()
    city[["CityId", "CountryId"]] = city[["CityId", "CountryId"]].apply(_to_int)
    raw_names = city["CityName"].astype("string")
    city["CityName"] = _smart_title(_clean_text(city["CityName"]))
    changed = int(((raw_names.fillna("") != city["CityName"].fillna("")) & raw_names.notna()).sum())
    log.add("city", "Resolve city-name discrepancies",
            "Trimmed stray spaces and fixed ALL-CAPS / lower-case spellings", changed)
    n_missing = int(city["CityName"].isna().sum())
    city["CityName"] = city["CityName"].fillna("Unknown")
    log.add("city", "Missing city names", "Missing / '-' names labelled 'Unknown'", n_missing)
    before = len(city)
    city = city.dropna(subset=["CityId"]).drop_duplicates("CityId")
    log.add("city", "Duplicate city ids", "Kept the first row per CityId", before - len(city))
    # flag (not drop) the same name appearing twice in one country: kept as separate ids
    dup_names = city[city.CityName != "Unknown"].duplicated(["CityName", "CountryId"], keep=False).sum()
    log.add("city", "Same name, same country", "Different CityIds sharing one name kept but flagged", dup_names)
    out["city"] = city.reset_index(drop=True)

    item = t["item"][EXPECTED_COLUMNS["item"]].copy()
    for c in ["AttractionId", "AttractionCityId", "AttractionTypeId"]:
        item[c] = _to_int(item[c])
    item["Attraction"] = _clean_text(item["Attraction"])
    item["AttractionAddress"] = _clean_text(item["AttractionAddress"])
    n_addr = int(item["AttractionAddress"].isna().sum())
    item["AttractionAddress"] = item["AttractionAddress"].fillna("Address not available")
    before = len(item)
    item = item.dropna(subset=["AttractionId", "Attraction"]).drop_duplicates("AttractionId")
    log.add("item", "Attraction table", f"Dropped rows with no id/name; {n_addr} missing addresses filled",
            before - len(item) + n_addr)
    out["item"] = item.reset_index(drop=True)
    return out


def clean_users(user: pd.DataFrame, lk: dict, log: CleaningLog) -> pd.DataFrame:
    u = user[EXPECTED_COLUMNS["user"]].copy()
    for c in u.columns:
        u[c] = _to_int(u[c])
    before = len(u)
    u = u.dropna(subset=["UserId"]).drop_duplicates("UserId")
    log.add("user", "Duplicate users", "Kept one row per UserId", before - len(u))

    # Fill missing geography from the hierarchy City -> Country -> Region -> Continent
    city_country = lk["city"].set_index("CityId")["CountryId"]
    country_region = lk["country"].set_index("CountryId")["RegionId"]
    region_cont = lk["region"].set_index("RegionId")["ContinentId"]

    n_city_missing = int(u["CityId"].isna().sum())
    u["CityId"] = u["CityId"].fillna(0)
    log.add("user", "Missing CityId", "Filled with 0 = 'Unknown city' (user rows kept)", n_city_missing)

    miss_country = u["CountryId"].isna()
    u.loc[miss_country, "CountryId"] = u.loc[miss_country, "CityId"].map(city_country)
    miss_region = u["RegionId"].isna()
    u.loc[miss_region, "RegionId"] = u.loc[miss_region, "CountryId"].map(country_region)
    miss_cont = u["ContinentId"].isna()
    u.loc[miss_cont, "ContinentId"] = u.loc[miss_cont, "RegionId"].map(region_cont)
    log.add("user", "Missing geography", "Country/Region/Continent derived from the location hierarchy",
            int(miss_country.sum() + miss_region.sum() + miss_cont.sum()))

    # Consistency check: region and continent must agree with the user's country
    exp_region = u["CountryId"].map(country_region)
    bad_region = exp_region.notna() & (u["CountryId"] > 0) & (u["RegionId"] != exp_region)
    u.loc[bad_region, "RegionId"] = exp_region[bad_region]
    exp_cont = u["RegionId"].map(region_cont)
    bad_cont = exp_cont.notna() & (u["RegionId"] > 0) & (u["ContinentId"] != exp_cont)
    u.loc[bad_cont, "ContinentId"] = exp_cont[bad_cont]
    log.add("user", "Hierarchy discrepancies", "Region/Continent corrected to match the user's country",
            int(bad_region.sum() + bad_cont.sum()))
    u = u.fillna(0).astype(int)
    return u.reset_index(drop=True)


def clean_transactions(tr: pd.DataFrame, lk: dict, users: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    t = tr[EXPECTED_COLUMNS["transaction"]].copy()
    n0 = len(t)

    before = len(t)
    t = t.drop_duplicates()
    log.add("transaction", "Exact duplicate rows", "Removed rows repeated across every column", before - len(t))
    before = len(t)
    t = t.drop_duplicates("TransactionId")
    log.add("transaction", "Duplicate TransactionId", "Kept the first occurrence", before - len(t))

    for c in ["TransactionId", "UserId", "VisitYear", "VisitMonth", "AttractionId"]:
        t[c] = _to_int(t[c])
    t["Rating"] = pd.to_numeric(t["Rating"], errors="coerce")

    # VisitMode may arrive as an id (1..5) or as text ('Family'); standardise to both
    modes = lk["mode"]
    id_to_name = dict(zip(modes.VisitModeId.astype(int), modes.VisitMode))
    name_to_id = {v.lower(): k for k, v in id_to_name.items()}
    vm = t["VisitMode"]
    as_num = pd.to_numeric(vm, errors="coerce")
    from_text = vm.astype("string").str.strip().str.lower().map(name_to_id)
    t["VisitModeId"] = as_num.fillna(from_text).astype("Int64")
    t["VisitMode"] = t["VisitModeId"].map(id_to_name)
    bad_mode = t["VisitMode"].isna() | t["VisitMode"].isin(["Unknown", "-"]) | (t["VisitModeId"] == 0)
    log.add("transaction", "Invalid VisitMode", "Rows with '-' / unknown visit mode removed (no label to learn)",
            int(bad_mode.sum()))
    t = t[~bad_mode]

    miss_key = t[["UserId", "AttractionId", "VisitYear", "VisitMonth", "Rating"]].isna().any(axis=1)
    log.add("transaction", "Missing values", "Rows missing a user, attraction, date or rating removed",
            int(miss_key.sum()))
    t = t[~miss_key]

    bad_rating = ~t["Rating"].between(1, 5)
    log.add("transaction", "Rating outliers", "Ratings outside the 1–5 scale are entry errors and were removed",
            int(bad_rating.sum()))
    t = t[~bad_rating]
    t["Rating"] = t["Rating"].round().astype(int)

    this_year = date.today().year
    bad_date = ~t["VisitMonth"].between(1, 12) | ~t["VisitYear"].between(1990, this_year)
    log.add("transaction", "Impossible dates", "Months outside 1–12 or implausible years removed",
            int(bad_date.sum()))
    t = t[~bad_date]

    orphan = ~t["AttractionId"].isin(lk["item"]["AttractionId"]) | ~t["UserId"].isin(users["UserId"])
    log.add("transaction", "Orphan keys", "Visits to unknown attractions or by unknown users removed",
            int(orphan.sum()))
    t = t[~orphan]

    # Standardised date: first day of the visit month
    t["VisitDate"] = pd.to_datetime(dict(year=t.VisitYear, month=t.VisitMonth, day=1))
    log.add("transaction", "Standardise dates", "Year + month combined into one VisitDate (YYYY-MM-01)", len(t))
    log.add("transaction", "Summary", f"{n0:,} raw rows -> {len(t):,} clean rows", n0 - len(t))
    return t.astype({"TransactionId": int, "UserId": int, "VisitYear": int, "VisitMonth": int,
                     "AttractionId": int, "VisitModeId": int}).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 4. Consolidate + feature engineering
# --------------------------------------------------------------------------------------
def build_master(trans: pd.DataFrame, users: pd.DataFrame, lk: dict) -> pd.DataFrame:
    cont = lk["continent"].rename(columns={"Continent": "UserContinent"})
    reg = lk["region"][["RegionId", "Region"]].rename(columns={"Region": "UserRegion"})
    ctry = lk["country"][["CountryId", "Country"]].rename(columns={"Country": "UserCountry"})
    city = lk["city"][["CityId", "CityName"]].rename(columns={"CityName": "UserCity"})

    u = (users.merge(cont, on="ContinentId", how="left")
              .merge(reg, on="RegionId", how="left")
              .merge(ctry, on="CountryId", how="left")
              .merge(city, on="CityId", how="left"))
    u = u.rename(columns={"ContinentId": "UserContinentId", "RegionId": "UserRegionId",
                          "CountryId": "UserCountryId", "CityId": "UserCityId"})
    for c in ["UserContinent", "UserRegion", "UserCountry", "UserCity"]:
        u[c] = u[c].fillna("Unknown")

    item = (lk["item"].merge(lk["type"], on="AttractionTypeId", how="left")
            .merge(lk["city"].rename(columns={"CityId": "AttractionCityId", "CityName": "AttractionCity",
                                               "CountryId": "AttractionCountryId"}),
                   on="AttractionCityId", how="left")
            .merge(lk["country"][["CountryId", "Country"]].rename(
                columns={"CountryId": "AttractionCountryId", "Country": "AttractionCountry"}),
                on="AttractionCountryId", how="left"))
    for c in ["AttractionType", "AttractionCity", "AttractionCountry"]:
        item[c] = item[c].fillna("Unknown")

    m = trans.merge(u, on="UserId", how="left").merge(item, on="AttractionId", how="left")

    # ---- engineered features (descriptive, used for EDA) ----
    m["VisitQuarter"] = "Q" + ((m.VisitMonth - 1) // 3 + 1).astype(str)
    m["Season"] = np.where(m.VisitMonth.isin(C.DRY_SEASON_MONTHS), "Dry season", "Wet season")
    m["Rating_scaled"] = (m.Rating - 1) / 4  # min-max normalisation of the 1–5 scale
    m["SatisfactionBand"] = pd.cut(m.Rating, [0, 2, 3, 5], labels=["Low (1-2)", "Neutral (3)", "High (4-5)"]).astype(str)

    g_attr = m.groupby("AttractionId")["Rating"]
    m["AttractionAvgRating"] = g_attr.transform("mean").round(3)
    m["AttractionVisitCount"] = g_attr.transform("size")
    g_user = m.groupby("UserId")["Rating"]
    m["UserVisitCount"] = g_user.transform("size")
    m["UserAvgRating"] = g_user.transform("mean").round(3)
    m["IsRepeatTraveller"] = (m.UserVisitCount > 1).astype(int)

    cols = ["TransactionId", "UserId", "VisitDate", "VisitYear", "VisitMonth", "VisitQuarter", "Season",
            "VisitModeId", "VisitMode", "AttractionId", "Attraction", "AttractionTypeId", "AttractionType",
            "AttractionCityId", "AttractionCity", "AttractionCountryId", "AttractionCountry", "AttractionAddress",
            "Rating", "Rating_scaled", "SatisfactionBand",
            "UserContinentId", "UserContinent", "UserRegionId", "UserRegion", "UserCountryId", "UserCountry",
            "UserCityId", "UserCity",
            "AttractionAvgRating", "AttractionVisitCount", "UserVisitCount", "UserAvgRating", "IsRepeatTraveller"]
    return m[cols].sort_values("TransactionId").reset_index(drop=True)


def build_user_profiles(m: pd.DataFrame) -> pd.DataFrame:
    """One row per user: travel behaviour aggregated from their visits."""
    g = m.groupby("UserId")
    prof = g.agg(UserContinent=("UserContinent", "first"), UserRegion=("UserRegion", "first"),
                 UserCountry=("UserCountry", "first"), UserCity=("UserCity", "first"),
                 Visits=("TransactionId", "size"), AvgRating=("Rating", "mean"),
                 RatingStd=("Rating", "std"), DistinctAttractions=("AttractionId", "nunique"),
                 DistinctTypes=("AttractionTypeId", "nunique"),
                 FirstYear=("VisitYear", "min"), LastYear=("VisitYear", "max"))
    prof["RatingStd"] = prof["RatingStd"].fillna(0)
    shares = pd.crosstab(m.UserId, m.VisitMode, normalize="index").reindex(columns=C.VISIT_MODES, fill_value=0)
    shares.columns = [f"Share_{c}" for c in shares.columns]
    avg_by_mode = m.pivot_table(index="UserId", columns="VisitMode", values="Rating", aggfunc="mean")
    avg_by_mode = avg_by_mode.reindex(columns=C.VISIT_MODES)
    avg_by_mode.columns = [f"AvgRating_{c}" for c in avg_by_mode.columns]
    prof = prof.join(shares).join(avg_by_mode.round(2))
    prof["MainVisitMode"] = m.groupby("UserId")["VisitMode"].agg(lambda s: s.mode().iat[0])
    prof["FavouriteType"] = m.groupby("UserId")["AttractionType"].agg(lambda s: s.mode().iat[0])
    prof["AvgRating"] = prof["AvgRating"].round(3)
    return prof.reset_index()


def build_attractions(m: pd.DataFrame, item_lk: pd.DataFrame) -> pd.DataFrame:
    cols = ["AttractionId", "Attraction", "AttractionTypeId", "AttractionType", "AttractionCityId",
            "AttractionCity", "AttractionCountryId", "AttractionCountry", "AttractionAddress"]
    base = m[cols].drop_duplicates("AttractionId").set_index("AttractionId")
    g = m.groupby("AttractionId")
    stats = g.agg(Visits=("TransactionId", "size"), AvgRating=("Rating", "mean"), RatingStd=("Rating", "std"),
                  UniqueVisitors=("UserId", "nunique"))
    shares = pd.crosstab(m.AttractionId, m.VisitMode, normalize="index").reindex(columns=C.VISIT_MODES, fill_value=0)
    shares.columns = [f"Share_{c}" for c in shares.columns]
    stats["TopVisitorContinent"] = g["UserContinent"].agg(lambda s: s.mode().iat[0])
    out = base.drop(columns=[c for c in base.columns if c == "AttractionId"], errors="ignore").join(stats).join(shares)
    out["AvgRating"] = out["AvgRating"].round(3)
    out["RatingStd"] = out["RatingStd"].fillna(0).round(3)
    # attractions that exist but were never visited are kept for the content-based recommender
    unseen = item_lk[~item_lk.AttractionId.isin(out.index)]
    if len(unseen):
        out = pd.concat([out, unseen.set_index("AttractionId")])
    return out.reset_index().sort_values("Visits", ascending=False)


def save_lookups(lk: dict, users: pd.DataFrame):
    C.LOOKUP_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in lk.items():
        df.to_csv(C.LOOKUP_DIR / f"{name}.csv", index=False)
    # the location hierarchy actually used by travellers, for cascading selectors in the app
    geo = (users[["ContinentId", "RegionId", "CountryId", "CityId"]].drop_duplicates()
           .merge(lk["continent"], on="ContinentId", how="left")
           .merge(lk["region"][["RegionId", "Region"]], on="RegionId", how="left")
           .merge(lk["country"][["CountryId", "Country"]], on="CountryId", how="left")
           .merge(lk["city"][["CityId", "CityName"]], on="CityId", how="left"))
    geo = geo.fillna({"Continent": "Unknown", "Region": "Unknown", "Country": "Unknown", "CityName": "Unknown"})
    geo.to_csv(C.LOOKUP_DIR / "geo_hierarchy.csv", index=False)


def run(raw_dir: Path = C.RAW_DIR) -> dict:
    """Full preparation step. Returns the in-memory tables for the later pipeline steps."""
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    log = CleaningLog()
    raw = load_raw(raw_dir)
    raw_shapes = {k: list(v.shape) for k, v in raw.items()}
    raw_missing = {k: {c: int(n) for c, n in v.isna().sum().items() if n} for k, v in raw.items()}

    lk = clean_lookups(raw, log)
    users = clean_users(raw["user"], lk, log)
    trans = clean_transactions(raw["transaction"], lk, users, log)
    master = build_master(trans, users, lk)
    profiles = build_user_profiles(master)
    attractions = build_attractions(master, lk["item"].merge(lk["type"], on="AttractionTypeId", how="left"))

    master.to_csv(C.MASTER_CSV, index=False)
    profiles.to_csv(C.USER_PROFILES_CSV, index=False)
    attractions.to_csv(C.ATTRACTIONS_CSV, index=False)
    save_lookups(lk, users)

    report = {
        "raw_files": {k: p.name for k, p in find_raw_files(raw_dir).items()},
        "raw_shapes": raw_shapes,
        "raw_missing": raw_missing,
        "steps": log.steps,
        "final": {"transactions": len(master), "users_with_visits": int(master.UserId.nunique()),
                  "attractions": int(master.AttractionId.nunique()), "columns": list(master.columns),
                  "years": [int(master.VisitYear.min()), int(master.VisitYear.max())]},
    }
    C.CLEANING_REPORT.write_text(json.dumps(report, indent=2))
    return {"master": master, "users": users, "lookups": lk, "profiles": profiles, "attractions": attractions}
