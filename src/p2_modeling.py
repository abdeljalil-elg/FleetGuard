"""Reproducible P2 workflow: CV, tuning, cost-based threshold and test report."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score)
from src.data import load_training_data, load_test_data
from src.pipeline import split_data, build_pipeline, get_cv, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

def cost(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(10 * fp + 500 * fn), int(fp), int(fn)

def evaluate(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    total, fp, fn = cost(y, pred)
    return {"threshold": float(threshold), "false_positives": fp,
            "false_negatives": fn, "recall": float(recall_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)), "cost": total}

def main():
    df = load_training_data()
    X, y = df.drop(columns="class"), df["class"].map({"neg": 0, "pos": 1})
    X_work, X_val, y_work, y_val = split_data(df)
    cv = get_cv()
    models = {
        "DummyClassifier": (build_pipeline(DummyClassifier(strategy="most_frequent")), {}),
        "LogisticRegression": (build_pipeline(LogisticRegression(max_iter=3000), scale=True),
          {"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"],
           "model__solver": ["liblinear"]}),
        "DecisionTree": (build_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
          {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5, 20],
           "model__class_weight": [None, "balanced"]}),
        "RandomForest": (build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
          {"model__n_estimators": [200], "model__max_depth": [None, 12],
           "model__min_samples_leaf": [1, 5], "model__class_weight": [None, "balanced"]})}
    rows, fitted = [], {}
    for name, (pipe, grid) in models.items():
        t = time.perf_counter()
        if grid:
            search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=-1, refit=True)
            search.fit(X_work, y_work); estimator, params = search.best_estimator_, search.best_params_
        else:
            estimator, params = pipe.fit(X_work, y_work), {}
        scores = cross_validate(estimator, X_work, y_work, cv=cv, scoring="average_precision", n_jobs=-1)
        rows.append({"model": name, "ap_mean": scores["test_score"].mean(),
                     "ap_std": scores["test_score"].std(), **{f"fold_{i+1}": v for i,v in enumerate(scores["test_score"])},
                     "seconds": time.perf_counter()-t, "best_params": json.dumps(params, default=str)})
        fitted[name] = estimator
    comparison = pd.DataFrame(rows).sort_values("ap_mean", ascending=False)
    best_name = comparison.iloc[0]["model"]; best = fitted[best_name]
    val_scores = best.predict_proba(X_val)[:, 1]
    thresholds = np.round(np.arange(0.05, 1.00, 0.05), 2)
    threshold_table = pd.DataFrame([evaluate(y_val, val_scores, t) for t in thresholds])
    optimal = threshold_table.loc[threshold_table.cost.idxmin()].to_dict()
    final = {"best_model": best_name, "best_params": json.loads(comparison.iloc[0].best_params),
             "cv_ap_mean": float(comparison.iloc[0].ap_mean), "cv_ap_std": float(comparison.iloc[0].ap_std),
             "validation_at_0.50": evaluate(y_val, val_scores, .5), "optimal_threshold": optimal}
    pd.DataFrame({"y_true": y_val.to_numpy(), "score": val_scores}).to_csv(OUT / "validation.csv", index=False)
    comparison.to_csv(OUT / "model_comparison.csv", index=False); threshold_table.to_csv(OUT / "thresholds.csv", index=False)
    try:
        test = load_test_data(); test_scores = best.predict_proba(test)[:, 1]
        final["test_note"] = "Official test set has no labels; only scores were exported."
        pd.DataFrame({"score": test_scores}).to_csv(OUT / "test_scores.csv", index=False)
    except (FileNotFoundError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        final["test_note"] = str(exc)
    (OUT / "final_results.json").write_text(json.dumps(final, indent=2, default=str), encoding="utf-8")
    print(json.dumps(final, indent=2, default=str))

if __name__ == "__main__": main()
