<<<<<<< HEAD
# 🌾 Explainable Crop Recommendation System

An end-to-end **explainable machine learning** project: given soil and climate
conditions (N, P, K, temperature, humidity, pH, rainfall), the system recommends
one of 22 crops — **and explains every prediction** using SHAP.

Built as a case study for a book chapter on Explainable AI (XAI), and as a
demonstration of a complete, reproducible tabular-ML workflow: EDA → model
comparison → explainability → interactive app.

---

## ✨ Features

- **Model comparison done properly** — Logistic Regression baseline vs Random
  Forest vs XGBoost, selected by 5-fold stratified cross-validation on the
  training split only; the test set is touched exactly once.
- **Global explainability** — SHAP feature-importance and beeswarm plots
  showing what the model relies on across all 22 crops.
- **Local explainability** — a SHAP waterfall for *every individual
  prediction*: which features pushed toward the recommended crop, and by how much.
- **Interactive Streamlit app** — sliders for field conditions → top-3 crops
  with probabilities → plain-language reasons → live waterfall plot → mini
  model card.
- **Reproducible by construction** — one seed (42), one canonical split shared
  by every module, pinned requirements, all figures regenerable from code.

## 🗂 Project structure

```
explainable-crop-recommendation/
├── app/streamlit_app.py        # interactive app (predict + explain)
├── data/                       # place Crop_recommendation.csv here (gitignored)
├── models/                     # best_model.pkl, label_encoder.pkl, metrics.json
├── notebooks/01_eda_baseline.ipynb   # EDA + baseline walkthrough
├── reports/figures/            # all generated figures (300 dpi)
├── src/
│   ├── config.py               # paths, constants, input ranges
│   ├── data.py                 # loading, validation, canonical split
│   ├── train.py                # model comparison + best-model persistence
│   └── explain.py              # SHAP global/local figures
├── requirements.txt
└── README.md
```

## 🚀 Quickstart

```bash
# 1. clone & environment
git clone <your-repo-url>
cd explainable-crop-recommendation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Kaggle API — one-time setup (enables automatic dataset download)
#    kaggle.com -> Settings -> API -> "Create New Token" -> save kaggle.json to:
#       Linux/Mac:  ~/.kaggle/kaggle.json   && chmod 600 ~/.kaggle/kaggle.json
#       Windows:    C:\Users\<you>\.kaggle\kaggle.json
#    (never commit this file — it's gitignored)

# 3. train & compare models — the dataset downloads automatically on first run
#    (or fetch it explicitly first: python -m src.download)
python -m src.train

# 4. generate global SHAP figures (writes reports/figures/)
python -m src.explain

# 5. launch the app
streamlit run app/streamlit_app.py
```

## 📊 Results

> Numbers below are from **my run** on the Kaggle dataset — regenerate with
> `python -m src.train` (fixed seed ⇒ you should reproduce them exactly).

| Model | CV accuracy (5-fold) | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Logistic Regression (baseline) | _fill after run_ | _fill_ | _fill_ |
| Random Forest | _fill_ | _fill_ | _fill_ |
| XGBoost | _fill_ | _fill_ | _fill_ |

Selected model: **_fill_** (best CV accuracy). Full per-class report is printed
by `src/train.py`; machine-readable metrics in `models/metrics.json`.

## 🔍 Explainability

- `reports/figures/05_shap_global_importance.png` — mean |SHAP| per feature
  across all crops.
- `reports/figures/06_shap_beeswarm_rice.png` — how feature *values* (high/low)
  push predictions toward one class.
- `reports/figures/07_shap_waterfall_example.png` — a single prediction
  decomposed feature-by-feature from the model's base value.
- The app computes a fresh waterfall + plain-language explanation for every
  user input.

## 🧠 Understanding checklist (interview prep)

If this project is on your resume, you should be able to answer:

1. Why a **stratified** train/test split with 22 classes?
2. Why is the scaler fitted on the training set only — and which way would
   accuracy move if you leaked?
3. Why select the model by **cross-validation** rather than test accuracy?
4. What is a Shapley value, in one sentence? What do the four SHAP axioms
   guarantee?
5. In the waterfall plot, what are `E[f(X)]` and `f(x)`?
6. Why can correlated features (e.g., soil nutrients) make SHAP attributions
   tricky to read?

## ⚠️ Limitations

Educational demo. The dataset does not cover all regions, seasons, soil types,
irrigation practices, or market economics — not a substitute for local
agronomic advice.

## 🙏 Acknowledgements

- Dataset: *Crop Recommendation Dataset* — Atharva Ingle (Kaggle).
- SHAP: Lundberg & Lee (2017), *A Unified Approach to Interpreting Model
  Predictions*, NeurIPS.
=======
# AI_BASED-CROP-RECOMMENDATION-SYSTEM
Explainable crop recommendation system: Random Forest (99.3% accuracy) predicts the best crop from soil &amp; climate data, with SHAP explaining every prediction — global, class-level &amp; local views plus an interactive Streamlit app. Fully reproducible. Part of an XAI book chapter.
>>>>>>> f0fb358494bd02a158afb50af5a8822d2b42c764
