"""
Runs the whole project end to end:

    python run_pipeline.py

1. cleans and joins the raw tables in data/raw/
2. builds the SQLite database
3. trains and compares the regression and classification models
4. evaluates the recommender
5. segments travellers
6. writes insights, metrics and the project report
"""
import json
import time
import warnings
from pathlib import Path

import pandas as pd

from src import config as C
from src import data_prep, insights, recommender, report, segmentation, sql_db, train_models

warnings.filterwarnings("ignore")


def main(raw_dir: Path = C.RAW_DIR):
    t0 = time.time()
    print("1/6  Cleaning and joining the raw tables ...")
    prep = data_prep.run(raw_dir)
    master, lookups = prep["master"], prep["lookups"]
    print(f"     {len(master):,} clean visits")

    print("2/6  Building the SQLite database ...")
    trans = master[["TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitModeId", "AttractionId", "Rating"]]
    sql_db.build_database(trans, prep["users"], lookups)

    print("3/6  Training regression and classification models ...")
    metrics = train_models.run(master)

    print("4/6  Evaluating the recommender ...")
    metrics["recommendation"] = recommender.evaluate(master, prep["attractions"])

    print("5/6  Segmenting travellers ...")
    profiles, seg_summary = segmentation.run(prep["profiles"])
    profiles.to_csv(C.USER_PROFILES_CSV, index=False)

    print("6/6  Writing insights and the report ...")
    ins = insights.build(master, prep["attractions"], metrics, seg_summary)
    C.METRICS_JSON.write_text(json.dumps(metrics, indent=2, default=float))
    C.SEGMENTS_JSON.write_text(json.dumps(seg_summary, indent=2, default=float))
    C.INSIGHTS_JSON.write_text(json.dumps(ins, indent=2, default=float))
    cleaning = json.loads(C.CLEANING_REPORT.read_text())
    report.write(master, cleaning, metrics, seg_summary, ins)
    report.update_readme(cleaning, metrics, seg_summary)
    print(f"Done in {time.time() - t0:.0f}s. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else C.RAW_DIR)
