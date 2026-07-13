"""Train and compare models, then persist the best one.

Run from the project root:
    python -m src.train

Compares:  LogisticRegression (baseline) · RandomForest · XGBoost
Selection: 5-fold stratified CV accuracy on the TRAIN set.
Reporting: held-out TEST accuracy (test set is never used for selection/tuning).
Artifacts: models/best_model.pkl, models/label_encoder.pkl, models/metrics.json
"""
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (CV_FOLDS, ENCODER_PATH, METRICS_PATH, MODEL_DIR,
                        MODEL_PATH, RANDOM_STATE)
from src.data import load_data, split_data


def build_models() -> dict:
    """The three candidates. Trees get raw features; LogReg gets scaling."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="mlogloss",
        ),
    }


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    # Uniform numeric labels for all models (XGBoost requires them).
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}

    print(f"{'model':<22}{'CV acc (mean±std)':<22}{'test acc':<10}{'test macro-F1':<14}")
    print("-" * 68)

    for name, model in build_models().items():
        cv_scores = cross_val_score(model, X_train, y_train_enc, cv=cv,
                                    scoring="accuracy", n_jobs=-1)
        model.fit(X_train, y_train_enc)
        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test_enc, y_pred)
        macro_f1 = f1_score(y_test_enc, y_pred, average="macro")

        results[name] = {
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "test_accuracy": float(test_acc),
            "test_macro_f1": float(macro_f1),
        }
        fitted[name] = model
        print(f"{name:<22}{cv_scores.mean():.4f} ± {cv_scores.std():.4f}     "
              f"{test_acc:<10.4f}{macro_f1:<14.4f}")

    # Select by CV performance (never by test performance).
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best_model = fitted[best_name]
    print(f"\nBest by CV: {best_name}")

    y_pred_best = best_model.predict(X_test)
    print("\nHeld-out test report (best model):\n")
    print(classification_report(y_test_enc, y_pred_best,
                                target_names=encoder.classes_))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    print(f"Saved: {MODEL_PATH.name}, {ENCODER_PATH.name}, {METRICS_PATH.name} "
          f"-> {MODEL_DIR}")


if __name__ == "__main__":
    main()
