"""Loads the cleaned tables into a SQLite database so the analysis can also be done in SQL."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from . import config as C

SCHEMA_FILE = C.ROOT / "sql" / "schema.sql"
QUERIES_FILE = C.ROOT / "sql" / "analysis_queries.sql"


def build_database(trans: pd.DataFrame, users: pd.DataFrame, lookups: dict, path: Path = C.SQLITE_DB):
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA_FILE.read_text())
    lk = lookups
    lk["continent"].to_sql("continent", con, if_exists="append", index=False)
    lk["region"].to_sql("region", con, if_exists="append", index=False)
    lk["country"].to_sql("country", con, if_exists="append", index=False)
    lk["city"].to_sql("city", con, if_exists="append", index=False)
    lk["type"].to_sql("attraction_type", con, if_exists="append", index=False)
    lk["mode"].to_sql("visit_mode", con, if_exists="append", index=False)
    lk["item"].to_sql("attraction", con, if_exists="append", index=False)
    users.to_sql("traveller", con, if_exists="append", index=False)
    t = trans[["TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitModeId", "AttractionId", "Rating"]]
    t.to_sql("visit", con, if_exists="append", index=False)
    con.commit()
    con.close()


def load_named_queries(path: Path = QUERIES_FILE) -> dict[str, str]:
    """Parses '-- name: Title' blocks from the .sql file."""
    queries, name, buf = {}, None, []
    for line in path.read_text().splitlines():
        if line.startswith("-- name:"):
            if name:
                queries[name] = "\n".join(buf).strip()
            name, buf = line.replace("-- name:", "").strip(), []
        elif name:
            buf.append(line)
    if name:
        queries[name] = "\n".join(buf).strip()
    return queries
