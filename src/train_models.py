"""
Train -> validate -> test for the two supervised tasks.

* Regression     : predict the Rating (1–5) a traveller gives an attraction.
* Classification : predict the VisitMode (Business / Couples / Family / Friends / Solo).

Several models are compared on a validation split; the best one is chosen on the
validation score and every model is then reported on an untouched test split.
"""
from __future__ import annotations

import gc
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

from . import config as C
from .features import (CLASSIFIER_FEATURES, LINEAR_CATEGORICAL, LINEAR_CATEGORICAL_REG,
                       REGRESSOR_FEATURES, HistoryEncoder, out_of_fold)

RS = C.RANDOM_STATE
MAX_MODEL_MB = 90  # stay well under GitHub's 100 MB file limit


def split(master: pd.DataFrame):
    """70 / 15 / 15 split, stratified on VisitMode so every class is in every split."""
    train, temp = train_test_split(master, test_size=0.30, stratify=master.VisitMode, random_state=RS)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp.VisitMode, random_state=RS)
    return train, val, test


def build_feature_frames(master: pd.DataFrame):
    train, val, test = split(master)
    train_x = out_of_fold(train)
    enc = HistoryEncoder().fit(train)
    return train_x, enc.transform(val), enc.transform(test), (len(train), len(val), len(test))


HIGH_CARD_IDS = {"UserRegionId", "UserCountryId", "UserCityId", "AttractionId", "AttractionCityId",
                 "UserContinentId", "AttractionTypeId", "VisitModeId"}


def _linear_pre(features, categorical):
    """Linear models: one-hot the low-cardinality codes, scale the numeric features,
    and leave out raw high-cardinality ids (their signal arrives via the history features)."""
    numeric = [f for f in features if f not in categorical and f not in HIGH_CARD_IDS]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),          # normalisation for faster, stable convergence
    ])


# --------------------------------------------------------------------------------------
# Regression
# --------------------------------------------------------------------------------------
def regression_models():
    pre = _linear_pre(REGRESSOR_FEATURES, LINEAR_CATEGORICAL_REG)
    return {
        "Baseline (mean rating)": DummyRegressor(),
        "Linear Regression": Pipeline([("pre", pre), ("model", LinearRegression())]),
        "Ridge Regression": Pipeline([("pre", _linear_pre(REGRESSOR_FEATURES, LINEAR_CATEGORICAL_REG)),
                                      ("model", Ridge(alpha=3.0))]),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=16, min_samples_leaf=8, max_samples=0.6,
                                               n_jobs=2, random_state=RS),
        "LightGBM": LGBMRegressor(n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=40,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=RS),
        "XGBoost": XGBRegressor(n_estimators=500, learning_rate=0.04, max_depth=6, min_child_weight=5,
                                subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=RS),
    }


def _reg_scores(y, p):
    mse = mean_squared_error(y, p)
    return {"R2": r2_score(y, p), "MSE": mse, "RMSE": float(np.sqrt(mse)), "MAE": mean_absolute_error(y, p)}


def train_regression(train_x, val_x, test_x):
    F = REGRESSOR_FEATURES
    results, fitted = [], {}
    for name, model in regression_models().items():
        t0 = time.time()
        model.fit(train_x[F], train_x.Rating)
        pv = np.clip(model.predict(val_x[F]), 1, 5)
        pt = np.clip(model.predict(test_x[F]), 1, 5)
        row = {"Model": name, "TrainSeconds": round(time.time() - t0, 1)}
        row.update({f"Val_{k}": round(v, 4) for k, v in _reg_scores(val_x.Rating, pv).items()})
        row.update({f"Test_{k}": round(v, 4) for k, v in _reg_scores(test_x.Rating, pt).items()})
        results.append(row)
        if not name.startswith("Baseline"):
            fitted[name] = model
            keep = sorted(fitted, key=lambda n: next(r["Val_RMSE"] for r in results if r["Model"] == n))[:2]
            fitted = {n: fitted[n] for n in keep}   # hold at most two models in memory
            gc.collect()
        print(f"  [regression] {name:<24} val RMSE {row['Val_RMSE']:.4f}  test R2 {row['Test_R2']:.4f}")
    table = pd.DataFrame(results)
    ranked = list(table[~table.Model.str.startswith("Baseline")].sort_values("Val_RMSE").Model)
    fitted = {n: fitted[n] for n in ranked[:2]}   # keep memory low: only the two best stay loaded
    gc.collect()
    return table, fitted, ranked[:2]


# --------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------
def classification_models():
    return {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([("pre", _linear_pre(CLASSIFIER_FEATURES, LINEAR_CATEGORICAL)),
                                         ("model", LogisticRegression(max_iter=2000, C=1.0))]),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=18, min_samples_leaf=5, max_samples=0.6,
                                                n_jobs=2, random_state=RS),
        "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=RS),
        "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, min_child_weight=3,
                                 subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=RS,
                                 eval_metric="mlogloss"),
    }


def _clf_scores(y, p):
    return {
        "Accuracy": accuracy_score(y, p),
        "Precision_w": precision_score(y, p, average="weighted", zero_division=0),
        "Recall_w": recall_score(y, p, average="weighted", zero_division=0),
        "F1_w": f1_score(y, p, average="weighted", zero_division=0),
        "F1_macro": f1_score(y, p, average="macro", zero_division=0),
    }


def train_classification(train_x, val_x, test_x):
    F = CLASSIFIER_FEATURES
    classes = C.VISIT_MODES
    to_int = {m: i for i, m in enumerate(classes)}
    ytr, yva, yte = (d.VisitMode.map(to_int).to_numpy() for d in (train_x, val_x, test_x))
    results, fitted = [], {}
    for name, model in classification_models().items():
        t0 = time.time()
        model.fit(train_x[F], ytr)
        pv, pt = model.predict(val_x[F]), model.predict(test_x[F])
        row = {"Model": name, "TrainSeconds": round(time.time() - t0, 1)}
        row.update({f"Val_{k}": round(v, 4) for k, v in _clf_scores(yva, pv).items()})
        row.update({f"Test_{k}": round(v, 4) for k, v in _clf_scores(yte, pt).items()})
        results.append(row)
        if not name.startswith("Baseline"):
            fitted[name] = model
            keep = sorted(fitted, key=lambda n: -next(r["Val_F1_w"] for r in results if r["Model"] == n))[:2]
            fitted = {n: fitted[n] for n in keep}
            gc.collect()
        print(f"  [classification] {name:<26} val F1w {row['Val_F1_w']:.4f}  test acc {row['Test_Accuracy']:.4f}")
    table = pd.DataFrame(results)
    ranked = list(table[~table.Model.str.startswith("Baseline")].sort_values("Val_F1_w", ascending=False).Model)
    fitted = {n: fitted[n] for n in ranked[:2]}
    gc.collect()
    return table, fitted, ranked[:2], (ytr, yva, yte)


# --------------------------------------------------------------------------------------
def _importance(model, X, y, scoring, n=3000):
    idx = np.random.default_rng(RS).choice(len(X), min(n, len(X)), replace=False)
    r = permutation_importance(model, X.iloc[idx], np.asarray(y)[idx], scoring=scoring, n_repeats=3,
                               random_state=RS, n_jobs=1)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
    return [{"feature": k, "importance": round(float(v), 5)} for k, v in imp.head(15).items()]


def _save_small_enough(ranked, fitted, path, payload_fn):
    """Save the best model that fits the size budget for GitHub (trees can be large)."""
    for name in ranked:
        joblib.dump(payload_fn(name, fitted[name]), path, compress=3)
        mb = path.stat().st_size / 1e6
        if mb <= MAX_MODEL_MB:
            return name, round(mb, 1)
        print(f"  {name} is {mb:.0f} MB - trying the next best model")
    raise RuntimeError("No model fits the size budget")


def run(master: pd.DataFrame) -> dict:
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Building leakage-safe features ...")
    train_x, val_x, test_x, sizes = build_feature_frames(master)

    print("Regression ...")
    reg_table, reg_fitted, reg_ranked = train_regression(train_x, val_x, test_x)
    print("Classification ...")
    clf_table, clf_fitted, clf_ranked, (ytr, yva, yte) = train_classification(train_x, val_x, test_x)

    full_encoder = HistoryEncoder().fit(master)   # statistics used by the app at prediction time
    joblib.dump(full_encoder, C.ENCODER_PATH, compress=3)

    best_reg, reg_mb = _save_small_enough(
        reg_ranked, reg_fitted, C.REGRESSOR_PATH,
        lambda n, m: {"name": n, "model": m, "features": REGRESSOR_FEATURES})
    best_clf, clf_mb = _save_small_enough(
        clf_ranked, clf_fitted, C.CLASSIFIER_PATH,
        lambda n, m: {"name": n, "model": m, "features": CLASSIFIER_FEATURES, "classes": C.VISIT_MODES})

    # ---- diagnostics for the app / report ----
    reg_model, clf_model = reg_fitted[best_reg], clf_fitted[best_clf]
    pred_test = np.clip(reg_model.predict(test_x[REGRESSOR_FEATURES]), 1, 5)
    sample = np.random.default_rng(RS).choice(len(test_x), min(3000, len(test_x)), replace=False)
    avp = pd.DataFrame({"Actual": test_x.Rating.to_numpy()[sample], "Predicted": pred_test[sample].round(3)})

    clf_pred = clf_model.predict(test_x[CLASSIFIER_FEATURES])
    cm = confusion_matrix(yte, clf_pred, labels=range(len(C.VISIT_MODES)))
    report = classification_report(yte, clf_pred, labels=range(len(C.VISIT_MODES)), target_names=C.VISIT_MODES,
                                   output_dict=True, zero_division=0)

    print("Permutation importance ...")
    reg_imp = _importance(reg_model, test_x[REGRESSOR_FEATURES], test_x.Rating, "neg_root_mean_squared_error")
    clf_imp = _importance(clf_model, test_x[CLASSIFIER_FEATURES], yte, "f1_weighted")

    return {
        "split_sizes": {"train": sizes[0], "validation": sizes[1], "test": sizes[2]},
        "regression": {"table": reg_table.to_dict("records"), "best": best_reg, "model_mb": reg_mb,
                       "importance": reg_imp, "actual_vs_pred": avp.to_dict("list"),
                       "features": REGRESSOR_FEATURES},
        "classification": {"table": clf_table.to_dict("records"), "best": best_clf, "model_mb": clf_mb,
                           "importance": clf_imp, "confusion_matrix": cm.tolist(), "classes": C.VISIT_MODES,
                           "report": report, "features": CLASSIFIER_FEATURES,
                           "class_distribution": master.VisitMode.value_counts().reindex(C.VISIT_MODES).fillna(0).astype(int).to_dict()},
    }
