import requests
import pandas as pd

BASE = "https://data.ademe.fr/data-fair/api/v1/datasets/dpe03existant"


COLS = ["numero_dpe", "date_etablissement_dpe", "etiquette_dpe",
        "code_departement_ban", "type_batiment", "periode_construction",
        "surface_habitable_logement", "type_energie_principale_chauffage",
        "zone_climatique", "classe_altitude", "qualite_isolation_enveloppe", "qualite_isolation_murs",
         "qualite_isolation_menuiseries"]

schema = requests.get(f"{BASE}/schema", timeout=60).json()
available = [c["key"] for c in schema]
missing = [c for c in COLS if c not in available]
print("Missing columns:", missing or "none")
cols = [c for c in COLS if c in available]

#1,000 rows per month and per departement
rows = []
for dep in ["59", "69", "13"]:  
    for m in pd.period_range("2025-01", "2025-12", freq="M"):
        start, end = m.start_time.date(), m.end_time.date()
        params = {
            "size": 3000,
            "select": ",".join(cols),
            "qs": f"code_departement_ban:{dep} AND "
                  f"date_etablissement_dpe:[{start} TO {end}]"
        }
        r = requests.get(f"{BASE}/lines", params=params, timeout=60)
        r.raise_for_status()  
        rows += r.json()["results"]

df = pd.DataFrame(rows).drop_duplicates("numero_dpe") #numero_dpe is unique identifier
df["target"] = df["etiquette_dpe"].isin(["F", "G"]).astype(int)  #1 if F or G
df.to_csv("dpe.csv", index=False) 
print(df.shape, df["target"].mean())

df = pd.read_csv("dpe.csv").drop(columns="_score", errors="ignore")

# Trial: keep whole buildings and use the building surface instead (needs "surface_habitable_immeuble" in COLS)
# df["surface"] = df["surface_habitable_logement"].fillna(df["surface_habitable_immeuble"])
# df = df.drop(columns=["surface_habitable_logement", "surface_habitable_immeuble"])

# Keep individual homes only: whole buildings have no home surface
df = df[df["type_batiment"] != "immeuble"]

# Drop the few rows with no wall insulation rating
df = df.dropna(subset=["qualite_isolation_murs"])

df.to_csv("dpe.csv", index=False)

# Number of homes and share of F/G in each departement
print(df.groupby("code_departement_ban")["target"].agg(["count", "mean"]))