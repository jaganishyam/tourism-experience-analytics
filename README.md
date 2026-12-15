# Tourism Experience Analytics: Classification, Prediction and Recommendation

An end-to-end tourism analytics project on visits to attractions in Bali and Java. It predicts the rating a traveller
will give an attraction, predicts who they are travelling with, and recommends attractions they are likely to enjoy.
All of it runs in an interactive Streamlit application.

**Domain:** Tourism  
**Skills:** Data cleaning and preprocessing, EDA, data visualisation, SQL, Streamlit, machine learning (regression,
classification, recommendation)

## Problem statement

Tourism agencies and travel platforms want to personalise recommendations, predict satisfaction and understand
traveller behaviour. This project analyses user preferences, travel patterns and attraction features to deliver:

1. **Regression**: predict the rating (1–5) a user will give a tourist attraction.
2. **Classification**: predict the visit mode: Business, Couples, Family, Friends or Solo.
3. **Recommendation**: a ranked list of attractions per traveller (collaborative, content-based and hybrid).

### Business use cases

| Use case | How the project addresses it |
| --- | --- |
| Personalised recommendations | Hybrid recommender for returning travellers; demographic + preference recommender for new ones |
| Tourism analytics | Hotspots, seasonality, source markets and rating gaps across attractions and regions |
| Customer segmentation | Visit-mode classifier and K-Means traveller segments with a promotion idea for each |
| Customer retention | Post-visit recommendations and loyalty ideas for repeat-traveller segments |

## Results

<!-- RESULTS:START -->
*Run `python run_pipeline.py` to fill this section with the results of your run.*
<!-- RESULTS:END -->

The full write-up (approach, cleaning log, findings, statistical tests, model comparison, segments and limitations)
is in [`reports/Project_Report.md`](reports/Project_Report.md).

## Dataset

Nine related tables: **Transaction** (visits, ratings, visit mode), **User** (traveller location), **City**,
**Country**, **Region**, **Continent**, **Type** (attraction categories), **Mode** (visit modes) and **Item**
(attractions with type, city and address).

## Approach

**1. Data preparation**
- Removed exact duplicates and duplicate transaction ids, ratings outside 1–5, impossible months and visits with a
  placeholder (`-`) visit mode.
- Standardised text (trimmed spaces, fixed ALL-CAPS city names), labelled `-` placeholders as *Unknown*.
- Filled missing traveller geography from the City → Country → Region → Continent hierarchy, and corrected regions or
  continents that contradicted the traveller's country.
- Combined year and month into one standard `VisitDate`; joined all nine tables into one consolidated dataset.

**2. Feature engineering**
- Integer-coded categories (VisitMode, Continent, Country, AttractionType); one-hot encoding for linear models.
- User profiles: visits, average rating, average rating per visit mode, share of trips per mode, types explored.
- Attraction profiles: popularity, average rating, visit-mode mix, visitor-continent mix.
- Leakage-safe history features: an attraction's previous average rating or a traveller's previous visit modes are
  computed **out-of-fold**, so no training row sees its own label.
- Calendar features (month sine/cosine, dry vs wet season); min-max scaled rating; standardised numeric inputs.

**3. Exploratory analysis**: traveller distribution across continents, regions and countries (with a year-by-year
choropleth map), attraction and type popularity versus ratings, visit mode versus demographics, rating distributions,
trends and seasonality. Claims are backed by chi-square, Kruskal-Wallis, Spearman and Cramér's V.

**4. Modelling**: a 70 / 15 / 15 stratified train / validation / test split.
- Regression: Linear, Ridge, Random Forest, LightGBM and XGBoost against a mean-rating baseline (R², MSE, RMSE, MAE).
- Classification: Logistic Regression, Decision Tree, Random Forest, LightGBM and XGBoost against a majority-class
  baseline (accuracy, precision, recall, weighted and macro F1, confusion matrix).
- Recommendation: item-based collaborative filtering, SVD matrix factorisation, content-based filtering and a hybrid
  whose weights are tuned on a separate half of the evaluation travellers. Scored by leave-one-out HitRate@5,
  Precision@5, Recall@5, MAP@5, NDCG@5 and rating RMSE / MAE.
- Segmentation: K-Means on behavioural user features, with k chosen by silhouette score.

**5. Insights**: every finding is computed from the data and paired with an action for marketing, operations or
retention.

## Streamlit application

| Page | What it does |
| --- | --- |
| Overview | Animated landing page with the project at a glance |
| Trip planner | Enter location, month and preferences → predicted visit mode + ranked attractions with expected ratings |
| Data preparation | Table relationships, cleaning log, feature engineering, downloadable cleaned dataset |
| Exploratory analysis | Filterable EDA with maps, animated rankings and statistical tests |
| SQL analysis | Business questions answered in SQL, plus a read-only query box |
| Rating prediction | Interactive rating predictor, model comparison, diagnostics, corrective-action heatmap |
| Visit mode prediction | Interactive classifier, model comparison, confusion matrix, per-class results |
| Recommendations | Returning and new traveller recommendations, similar attractions, evaluation metrics |
| Traveller segments | Segment sizes, profiles, satisfaction and promotion ideas |
| Insights and report | Actionable findings, statistical evidence, brief checklist and downloads |

## Project structure

```
tourism-experience-analytics/
├── app.py                     # Streamlit entry point (navigation)
├── app_pages/                 # one file per app page
├── ui/                        # theme, chart styling, cached data and prediction helpers
├── src/
│   ├── data_prep.py           # loading, cleaning, merging, feature engineering
│   ├── features.py            # leakage-safe history features
│   ├── train_models.py        # regression + classification, train / validate / test
│   ├── recommender.py         # collaborative, content-based, hybrid + evaluation
│   ├── segmentation.py        # K-Means traveller segments
│   ├── insights.py            # data-driven findings and statistical tests
│   ├── sql_db.py              # SQLite database builder
│   └── report.py              # writes reports/Project_Report.md
├── sql/                       # schema.sql and analysis_queries.sql
├── notebooks/                 # step-by-step analysis notebook
├── data/raw/                  # the nine original files (kept local)
├── data/processed/            # cleaned dataset, profiles, lookups, SQLite database
├── models/                    # trained models (.joblib)
├── reports/                   # metrics, insights, cleaning log, project report
├── run_pipeline.py            # runs everything end to end
└── requirements.txt
```

## Reproduce the results

```bash
pip install -r requirements.txt
python run_pipeline.py        # reads data/raw/, writes data/processed/, models/ and reports/
streamlit run app.py
```

## Author

**Shyam Jagani**, MSc Data Science (University of Essex)  
[LinkedIn](https://www.linkedin.com/in/shyam-jagani-356535141)
