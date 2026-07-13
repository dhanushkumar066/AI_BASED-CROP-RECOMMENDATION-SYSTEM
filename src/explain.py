"""SHAP explanations for the trained model.

Run from the project root (after `python -m src.train`):
    python -m src.explain

Produces (reports/figures/):
    05_shap_global_importance.png  — mean |SHAP| per feature across all classes
    06_shap_beeswarm_<crop>.png    — beeswarm for one class (chapter Figure 8)
    07_shap_waterfall_example.png  — local explanation, one instance (chapter Figure 9)
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.pipeline import Pipeline

from src.config import (ENCODER_PATH, FEATURES, FIG_DIR, MODEL_PATH,
                        RANDOM_STATE)
from src.data import load_data, split_data

BEESWARM_CROP = "rice"  # class showcased in the beeswarm figure


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_PATH), joblib.load(ENCODER_PATH)


def make_explainer(model, X_background):
    """TreeExplainer for tree models; model-agnostic fallback otherwise."""
    if isinstance(model, Pipeline):
        # e.g. scaler + logistic regression -> model-agnostic explainer
        background = shap.utils.sample(X_background, 100,
                                       random_state=RANDOM_STATE)
        return shap.Explainer(model.predict_proba, background,
                              feature_names=FEATURES)
    return shap.TreeExplainer(model)


def class_slice(explanation, class_idx):
    """Return the (samples, features) slice for one class, robust to output shape."""
    if explanation.values.ndim == 3:            # (samples, features, classes)
        return explanation[:, :, class_idx]
    return explanation                          # already 2-D


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {path}")


def main():
    model, encoder = load_artifacts()
    df = load_data()
    X_train, X_test, _, _ = split_data(df)

    explainer = make_explainer(model, X_train)
    # A sample keeps the model-agnostic fallback fast; trees are fast anyway.
    X_sample = X_test.sample(min(400, len(X_test)), random_state=RANDOM_STATE)
    explanation = explainer(X_sample)
    print("SHAP values computed:", explanation.values.shape)

    # ---- 1. Global importance: mean |SHAP| per feature over samples & classes
    vals = np.abs(explanation.values)
    mean_abs = vals.mean(axis=(0, 2)) if vals.ndim == 3 else vals.mean(axis=0)
    order = np.argsort(mean_abs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(FEATURES)[order], mean_abs[order], color="#2a9d8f")
    ax.set_xlabel("mean |SHAP value| (average impact on model output)")
    ax.set_title("Global feature importance across all 22 crops")
    save(fig, "05_shap_global_importance")

    # ---- 2. Beeswarm for one showcased class (chapter Figure 8)
    crop = BEESWARM_CROP if BEESWARM_CROP in encoder.classes_ else encoder.classes_[0]
    idx = int(np.where(encoder.classes_ == crop)[0][0])
    plt.figure()
    shap.plots.beeswarm(class_slice(explanation, idx), show=False, max_display=7)
    fig = plt.gcf()
    fig.suptitle(f"What drives predictions toward '{crop}'", y=1.02)
    save(fig, f"06_shap_beeswarm_{crop}")

    # ---- 3. Local waterfall for one instance (chapter Figure 9)
    x_one = X_sample.iloc[[0]]
    pred_idx = int(model.predict(x_one)[0])
    pred_crop = encoder.classes_[pred_idx]
    plt.figure()
    shap.plots.waterfall(class_slice(explanation, pred_idx)[0], show=False)
    fig = plt.gcf()
    fig.suptitle(f"Why this sample was predicted '{pred_crop}'", y=1.02)
    save(fig, "07_shap_waterfall_example")

    # ---- Console summary
    top = [FEATURES[i] for i in order[::-1][:3]]
    print(f"\nTop-3 globally important features: {', '.join(top)}")
    print(f"Beeswarm class: {crop} | Waterfall example predicted: {pred_crop}")


if __name__ == "__main__":
    main()
