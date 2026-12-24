import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.metrics import f1_score, get_scorer, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42
DEPS = {"13": "Bouches-du-Rhone", "69": "Rhone", "59": "Nord"}
SURFACE = "surface_habitable_logement"
NO_CLIMATE = [SURFACE, "type_batiment", "periode_construction",
              "type_energie_principale_chauffage", "classe_altitude"]
BASIC = NO_CLIMATE + ["zone_climatique"]
INSULATION = ["qualite_isolation_enveloppe", "qualite_isolation_murs",
              "qualite_isolation_menuiseries"]

MODELS = {
    "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                      {"max_depth": [3, 4, 5], "min_samples_leaf": [20, 100]}),
    "SVM": (SVC(class_weight="balanced"), {"C": [0.1, 1, 10], "gamma": ["scale", 0.03]}),
    "XGBoost": (XGBClassifier(subsample=0.8, random_state=SEED, n_jobs=1),
                {"n_estimators": [150, 400], "max_depth": [3, 6], "learning_rate": [0.03, 0.1]}),
}

results, fitted = [], {}


def run(exp, label, name, features, train, test):
    X, y = train[features], train["target"]
    model, grid = MODELS[name]
    if name == "XGBoost":
        model.set_params(scale_pos_weight=(y == 0).sum() / y.sum())
    prep = make_column_transformer(
        (StandardScaler(), [SURFACE]),
        (OneHotEncoder(handle_unknown="ignore"), [c for c in features if c != SURFACE]))
    search = GridSearchCV(Pipeline([("prep", prep), ("model", model)]),
                          {f"model__{k}": v for k, v in grid.items()}, scoring="f1",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-2)
    search.fit(X, y)

    best = fitted[exp, label] = search.best_estimator_
    pred = best.predict(test[features])
    auc = get_scorer("roc_auc")(best, test[features], test["target"])
    settings = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    save(exp, label, len(train), test["target"], pred, auc, settings)
    return pred


def save(exp, label, n_train, y, pred, auc, settings=""):
    results.append({"experiment": exp, "method": label, "train": n_train, "test": len(y),
                    "F1": f1_score(y, pred), "precision": precision_score(y, pred),
                    "recall": recall_score(y, pred), "ROC_AUC": auc, "settings": str(settings)})


def f1_gap(y, a, b, repeats=500):
    """F1(a) - F1(b) with a 95% bootstrap interval."""
    y, rng = y.to_numpy(), np.random.default_rng(SEED)

    def gap(i):
        return sum(sign * 2 * (y[i] & p[i]).sum() / (y[i].sum() + p[i].sum())
                   for sign, p in [(1, a), (-1, b)])

    low, high = np.percentile([gap(rng.integers(0, len(y), len(y))) for _ in range(repeats)],
                              [2.5, 97.5])
    return f"{gap(slice(None)):+.3f} [{low:+.3f}, {high:+.3f}]"


def show(exp, title):
    table = pd.DataFrame(results).query("experiment == @exp")
    print(f"\nExperiment {exp}: {title}")
    print(table.drop(columns=["experiment", "settings"]).round(3).to_string(index=False))


df = pd.read_csv("dpe.csv", dtype={"code_departement_ban": str})
is_test = df["date_etablissement_dpe"] >= "2025-10-01"
train, test = df[~is_test], df[is_test]
y_test = test["target"]

shortcut = (test["periode_construction"] == "avant 1948").to_numpy().astype(int)
save(1, "Built before 1948 = F/G", 0, y_test, shortcut, roc_auc_score(y_test, shortcut))
basic = run(1, "XGBoost, basic", "XGBoost", BASIC, train, test)
full = run(1, "XGBoost, basic + insulation", "XGBoost", BASIC + INSULATION, train, test)
show(1, "information")
print("F1 gain, basic vs shortcut:", f1_gap(y_test, basic, shortcut))
print("F1 gain, adding insulation:", f1_gap(y_test, full, basic))

# SVMs are slow, so all three models share the same 10,000 homes
sample = train.sample(10_000, random_state=SEED)
preds = {name: run(2, name, name, BASIC, sample, test) for name in MODELS}
show(2, "complexity")
for name in ["SVM", "XGBoost"]:
    print(f"F1 gain, {name} vs tree:", f1_gap(y_test, preds[name], preds["Decision tree"]))

gaps = {}
for code, dep in DEPS.items():
    others = train[train["code_departement_ban"] != code]
    mixed = train.sample(len(others), random_state=SEED)
    held_out = test[test["code_departement_ban"] == code]
    without = run(3, f"{dep}, without local data", "XGBoost", NO_CLIMATE, others, held_out)
    with_local = run(3, f"{dep}, with local data", "XGBoost", NO_CLIMATE, mixed, held_out)
    gaps[dep] = f1_gap(held_out["target"], without, with_local)
show(3, "transfer")
for dep, gap in gaps.items():
    print(f"F1 change without local data, {dep}:", gap)

pd.DataFrame(results).to_csv("results.csv", index=False)
joblib.dump(fitted, "models.joblib")
