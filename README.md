# Finding F and G homes without inspecting them

## Install

```
pip install pandas requests scikit-learn xgboost matplotlib
```

On a Mac, if XGBoost fails to load, also run `brew install libomp`.

## Run

From the project folder, in this order:

1. `python src/data.py` downloads and cleans the data (`dpe.csv`)
2. `python src/main.py` runs the three experiments (`results.csv`, `models.joblib`)
3. `python src/analysis.py` runs the SHAP and error analysis (`shap_importance.png`, `missed_homes.png`)

To reproduce our exact results, skip step 1 and use the `dpe.csv` provided: the online data may have changed.
