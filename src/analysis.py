import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

NAMES = {"surface_habitable_logement": "Surface", "type_batiment": "Building type",
         "periode_construction": "Construction period",
         "type_energie_principale_chauffage": "Heating energy",
         "classe_altitude": "Altitude", "zone_climatique": "Climate zone",
         "qualite_isolation_enveloppe": "Overall insulation",
         "qualite_isolation_murs": "Wall insulation",
         "qualite_isolation_menuiseries": "Window insulation"}
PANELS = {
    "period": ("Construction period", {"avant 1948": "Before 1948", "1948-1974": "1948-1974",
                                       "after 1974": "After 1974"}),
    "type_energie_principale_chauffage": ("Heating energy", {
        "Fioul domestique": "Heating oil", "Gaz naturel": "Natural gas",
        "Électricité": "Electricity", "Réseau de Chauffage urbain": "District heating"}),
    "type_batiment": ("Building type", {"maison": "House", "appartement": "Flat"}),
    "code_departement_ban": ("Département", {"59": "Nord", "69": "Rhône",
                                             "13": "Bouches-du-Rhône"}),
}


def shap_values(pipe, X):
    """SHAP values in log-odds, with one-hot columns summed back per feature."""
    booster = pipe["model"].get_booster()
    booster.set_param({"nthread": 6})
    values = booster.predict(xgb.DMatrix(pipe["prep"].transform(X)), pred_contribs=True)
    columns = pipe["prep"].get_feature_names_out()
    return pd.DataFrame({f: values[:, :-1][:, [f in c for c in columns]].sum(axis=1)
                         for f in X.columns}, index=X.index)


def bars(ax, values, title, xlabel, fmt, xmax):
    bar = ax.barh(values.index, values, height=0.6, color="#257de0")
    ax.bar_label(bar, fmt=fmt, padding=4)
    ax.invert_yaxis()
    ax.set(xlabel=xlabel, xlim=(0, xmax))
    ax.set_title(title, loc="left", fontsize=10)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(length=0)


plt.rcParams["font.size"] = 9
fitted = joblib.load("models.joblib")
models = {"Basic": fitted[1, "XGBoost, basic"],
          "Basic + insulation": fitted[1, "XGBoost, basic + insulation"]}

df = pd.read_csv("dpe.csv", dtype={"code_departement_ban": str})
test = df[df["date_etablissement_dpe"] >= "2025-10-01"].copy()
period = test["periode_construction"]
test["period"] = period.where(period.isin(["avant 1948", "1948-1974"]), "after 1974")
test["surface_band"] = pd.cut(test["surface_habitable_logement"], [0, 30, 50, 80, 120, np.inf],
                              right=False).astype(str)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, (label, pipe) in zip(axes, models.items()):
    X = test[pipe.feature_names_in_]
    test[label] = pipe.predict(X)
    importance = shap_values(pipe, X).abs().mean().rename(NAMES).sort_values(ascending=False)
    print(f"\nMean |SHAP|, {label}\n{importance.round(2).to_string()}")
    bars(ax, importance, label, "Mean |SHAP value| (log-odds)", "%.2f", 2.7)
fig.tight_layout()
fig.savefig("shap_importance.png", dpi=200)

fg = test[test["target"] == 1]
for label in models:
    missed = fg[label] == 0
    print(f"\n{label}: {missed.sum()} of {len(fg)} F/G homes missed ({missed.mean():.1%})")
    for col in ["etiquette_dpe", *PANELS, "surface_band", "qualite_isolation_murs",
                "qualite_isolation_enveloppe"]:
        table = missed.groupby(fg[col]).agg(homes="size", missed="sum", rate="mean")
        print(table[table["homes"] >= 20].round(3).to_string())
    false_alarms = test.loc[(test[label] == 1) & (test["target"] == 0), "etiquette_dpe"]
    print(f"{len(false_alarms)} false alarms, by real rating")
    print(false_alarms.value_counts(normalize=True).round(3).to_string())
print("\nF/G homes found (1) or missed (0) by each model")
print(pd.crosstab(fg["Basic"], fg["Basic + insulation"]))

fig, axes = plt.subplots(2, 2, figsize=(9, 4.6))
for ax, (col, (title, labels)) in zip(axes.flat, PANELS.items()):
    groups = (fg["Basic"] == 0).groupby(fg[col])
    rate, n = 100 * groups.mean(), groups.size()
    values = pd.Series({f"{name} (n={n[key]})": rate[key] for key, name in labels.items()})
    bars(ax, values, title, "F/G homes missed (%)", "%.0f%%", 100)
fig.tight_layout()
fig.savefig("missed_homes.png", dpi=200)
