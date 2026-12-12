"""Reproducible training + evaluation (Loan 2.0).

Defaults to labelled synthetic data because the Kaggle dataset is not in
this repo. With --data path/to/cs-training.csv the identical leakage-safe
code runs on the real data. Addresses the old caveat ("hyperparameters
tuned with class weights, reused unweighted") by tuning BOTH variants
separately with stratified CV on the training split only, then evaluating
once on the held-out test split. Writes reports/metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.preprocessing import TARGET, build_preprocessor, clean_data, load_data, split_data
from src.synthetic import make_synthetic

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
GRID = [
    {"max_iter": 150, "learning_rate": 0.06, "max_leaf_nodes": 15},
    {"max_iter": 250, "learning_rate": 0.04, "max_leaf_nodes": 31},
    {"max_iter": 100, "learning_rate": 0.08, "max_leaf_nodes": 15},
]


def make_pipeline(class_weight, params):
    return Pipeline([("prep", build_preprocessor()),
                     ("model", HistGradientBoostingClassifier(
                         class_weight=class_weight, random_state=SEED, **params))])


def scores(y, p):
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4)}


def tune(X, y, class_weight):
    """Small grid, 5-fold stratified CV on training data only, by ROC-AUC."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results = []
    for params in GRID:
        p = cross_val_predict(make_pipeline(class_weight, params), X, y,
                              cv=cv, method="predict_proba")[:, 1]
        results.append((roc_auc_score(y, p), params, scores(y, p)))
    results.sort(key=lambda r: r[0], reverse=True)
    return results[0][1], results[0][2]


def fairness_by_age(X_test, y_test, p):
    """Age-band calibration/flag-rate check. Age is a model feature and a
    restricted attribute in real lending; this is a diagnostic, not a
    fairness certification. Small bands are noisy."""
    bands = pd.cut(X_test["age"], [0, 35, 50, 65, 200],
                   labels=["<=35", "36-50", "51-65", "65+"])
    out = {}
    for band in bands.cat.categories:
        m = (bands == band).to_numpy()
        if m.sum() < 30 or len(np.unique(y_test[m])) < 2:
            out[str(band)] = {"n": int(m.sum()), "note": "too small"}
            continue
        out[str(band)] = {
            "n": int(m.sum()),
            "actual_default_rate": round(float(y_test[m].mean()), 4),
            "mean_predicted": round(float(p[m].mean()), 4),
            "flagged_at_15pct": round(float((p[m] >= 0.15).mean()), 4),
            "roc_auc": round(float(roc_auc_score(y_test[m], p[m])), 4),
        }
    return out


def calibration_deciles(y, p):
    q = pd.Series(pd.qcut(p, 10, duplicates="drop"))
    return [{"decile": i + 1, "predicted": round(float(p[q == c].mean()), 4),
             "actual": round(float(y[q == c].mean()), 4)}
            for i, c in enumerate(q.cat.categories)]


def run(data_path=None, synthetic_n=8000):
    if data_path:
        df, source = clean_data(load_data(Path(data_path))), f"real CSV: {data_path}"
    else:
        df = clean_data(make_synthetic(synthetic_n, SEED))
        source = f"SYNTHETIC data (n={synthetic_n}, seed={SEED}); not real borrowers"
    X_train, X_test, y_train, y_test = split_data(df, seed=SEED)
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()

    variants = {}
    for name, cw in [("class_weighted", "balanced"), ("unweighted", None)]:
        params, cv_scores = tune(X_train, y_train, cw)
        model = make_pipeline(cw, params).fit(X_train, y_train)
        p = model.predict_proba(X_test)[:, 1]
        variants[name] = {"best_params_tuned_separately": params,
                          "cv_on_train": cv_scores,
                          "held_out_test": scores(y_test, p),
                          "_p": p, "_model": model}
    final = variants["unweighted"]  # calibrated probabilities, as in v1
    result = {
        "data_source": source, "n_rows": int(len(df)),
        "default_rate": round(float(df[TARGET].mean()), 4),
        "split": "80/20 stratified, seed 42; tuning = 5-fold CV on train only",
        "class_weighted": {k: v for k, v in variants["class_weighted"].items()
                           if not k.startswith("_")},
        "unweighted_final": {k: v for k, v in final.items()
                             if not k.startswith("_")},
        "calibration_deciles_test": calibration_deciles(y_test, final["_p"]),
        "age_band_check_test": fairness_by_age(X_test, y_test, final["_p"]),
        "caveat_addressed": "Each variant tuned separately; unweighted model "
                            "no longer reuses class-weighted hyperparameters.",
    }
    return result, final["_model"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to cs-training.csv (real Kaggle data)")
    ap.add_argument("--synthetic-n", type=int, default=8000)
    ap.add_argument("--save-model", action="store_true",
                    help="save final model (only sensible with --data)")
    args = ap.parse_args()
    result, model = run(args.data, args.synthetic_n)
    out = ROOT / "reports" / "metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if args.save_model:
        import joblib
        joblib.dump(model, ROOT / "models" / "loan_default_model.joblib")
        print("saved models/loan_default_model.joblib")
