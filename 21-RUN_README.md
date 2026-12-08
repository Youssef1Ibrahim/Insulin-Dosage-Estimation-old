# How to run everything

This file covers the model notebooks, the comparison, the LIME/SHAP notebook and the
prediction interface. The data notebooks (`load_data`, `cleaning`, `eda`, `features`)
are unchanged and still run first.

## What you need

```bash
pip install pandas numpy scikit-learn xgboost lime shap streamlit joblib matplotlib
```

The versions used for the runs in this delivery: pandas 2.3.3, numpy 2.2.6,
scikit-learn 1.7.2, xgboost 3.2.0, shap 0.49.1, streamlit 1.65.0, Python 3.10.
The notebooks also run on Colab: if `data/train.csv` is not next to them they read the
raw GitHub link instead.

## Order

Run the model notebooks from the `notebooks/` folder, then the comparison, then LIME/SHAP:

| # | notebook | time | what it does |
|---|---|---|---|
| 1 | `linear_regression.ipynb` | a few seconds | baseline |
| 2 | `ridge_lasso.ipynb` | a few seconds | Ridge and Lasso, the better one is kept |
| 3 | `decision_tree.ipynb` | a few seconds | one tree |
| 4 | `random_forest.ipynb` | about 1.5 minutes | 200 trees, the winner |
| 5 | `svr.ipynb` | about 1.5 minutes | RBF support vector regression |
| 6 | `knn.ipynb` | a few seconds | k nearest neighbours |
| 7 | `xgboost.ipynb` | a few seconds | the bonus model |
| 8 | `comparison.ipynb` | a few seconds | reads all metrics, builds the table, saves `models/best_model.joblib` |
| 9 | `lime_shap.ipynb` | about 20 seconds | LIME and SHAP on the winner |

Every model notebook is independent: each one reads `data/train.csv` and `data/test.csv`,
fits its own model and writes `models/<name>.joblib` plus `models/<name>_metrics.json`.
`comparison.ipynb` needs all seven metrics files to exist, and `lime_shap.ipynb` needs
`models/best_model.joblib`, so run them in the order above.

## What the notebooks write

- `models/<name>.joblib`: the fitted Pipeline (imputer, scaler, regressor) for each model
- `models/<name>_metrics.json`: best parameters, cross validation RMSE, test MSE/RMSE/R2/MAE, fit time
- `models/best_model.joblib` and `models/best_model.json`: the winning model, written by the comparison notebook
- `reports/model_comparison.csv`: the full comparison table
- `reports/figures/*.png`: predicted against actual for each model, the comparison chart, LIME and SHAP figures
- `reports/shap_top_features.json`: mean absolute SHAP value per feature

`models/*.joblib` is already in `.gitignore`, so the model files stay out of the repository.
The small JSON files can be committed.

## The prediction interface

```bash
pip install -r gui/requirements.txt
streamlit run gui/app.py
```

It loads `models/best_model.joblib` and asks for the 13 features. The glucose change is
computed from the two glucose readings. If the pump did not report a basal rate, untick the
box and the imputer inside the pipeline fills the median, the same way it was filled in training.

## The explanation document

`reports/project-explanation-en-ar.pdf`: what was added, what each notebook does, the real
comparison numbers, how to run the interface, what is still left to do by hand, and the limits
worth writing in the discussion. English, with the Arabic translation under each part.
