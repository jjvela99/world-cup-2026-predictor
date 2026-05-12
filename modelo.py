import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
from fifa_ranking import FIFA_POINTS, MAX_POINTS

def fifa_score(equipo):
    return FIFA_POINTS.get(equipo, 1000.0) / MAX_POINTS

# ── Cargar datos ──────────────────────────────────────────────────────────
results = pd.read_csv("data/results.csv")
elo     = pd.read_csv("data/eloratings.csv")

results["date"] = pd.to_datetime(results["date"])
elo["date"] = pd.to_datetime(elo["date"], format="mixed")

# Filtrar post-2000
results = results[results["date"] >= pd.Timestamp("2000-01-01")].copy()

torneos_importantes = [
    "FIFA World Cup", "FIFA World Cup qualification",
    "UEFA Euro", "UEFA Euro qualification",
    "Copa América", "Copa América qualification",
    "African Cup of Nations", "African Cup of Nations qualification",
    "AFC Asian Cup", "AFC Asian Cup qualification",
    "Gold Cup", "Gold Cup qualification",
    "UEFA Nations League",
    "CONCACAF Nations League", "CONCACAF Nations League qualification",
    "CONCACAF Championship", "CONCACAF Championship qualification",
    "Confederations Cup",
    "Oceania Nations Cup", "Oceania Nations Cup qualification",
    "EAFF Championship", "WAFF Championship",
    "SAFF Cup", "AFF Championship",
    "Arab Cup", "Gulf Cup",
    "Olympic Games",
]
results = results[results["tournament"].isin(torneos_importantes)].copy()
print(f"Partidos: {len(results)}")

# ── Join ELO ──────────────────────────────────────────────────────────────
# Para cada partido, obtener el ELO del equipo local y visitante en esa fecha
elo_home = elo.rename(columns={"team": "home_team", "rating": "elo_home"})[["date","home_team","elo_home"]]
elo_away = elo.rename(columns={"team": "away_team", "rating": "elo_away"})[["date","away_team","elo_away"]]

df = results.merge(elo_home, on=["date","home_team"], how="left")
df = df.merge(elo_away, on=["date","away_team"], how="left")

# Rellenar ELO faltantes con la media global
elo_mean = elo["rating"].mean()
df["elo_home"] = df["elo_home"].fillna(elo_mean)
df["elo_away"] = df["elo_away"].fillna(elo_mean)
df["elo_diff"] = df["elo_home"] - df["elo_away"]

print(f"ELO match rate: {df['elo_home'].notna().mean():.1%}")

# ── Variable objetivo ─────────────────────────────────────────────────────
def get_result(row):
    if row["home_score"] > row["away_score"]: return "home_win"
    elif row["home_score"] < row["away_score"]: return "away_win"
    else: return "draw"

df["result"] = df.apply(get_result, axis=1)

# ── Stats por equipo (simples, ELO hace el trabajo pesado) ────────────────
equipos = pd.concat([df["home_team"], df["away_team"]]).unique()
stats = {}
for eq in equipos:
    local  = df[df["home_team"] == eq]
    visita = df[df["away_team"] == eq]
    total  = len(local) + len(visita)
    if total == 0: continue
    wins = len(local[local["result"] == "home_win"]) + len(visita[visita["result"] == "away_win"])
    gf   = local["home_score"].sum() + visita["away_score"].sum()
    gc   = local["away_score"].sum() + visita["home_score"].sum()
    
    # ELO actual del equipo (último valor disponible)
    elo_eq = elo[elo["team"] == eq].sort_values("date")
    elo_actual = float(elo_eq["rating"].iloc[-1]) if len(elo_eq) > 0 else elo_mean
    
    stats[eq] = {
        "win_rate":     wins / total,
        "goles_avg":    gf / total if total > 0 else 1.2,
        "goles_contra": gc / total if total > 0 else 1.2,
        "elo_actual":   elo_actual,
        "fifa_score":   fifa_score(eq),
    }

print(f"Equipos: {len(stats)}")

# ── Features ──────────────────────────────────────────────────────────────
df["neutral"]  = df["neutral"].astype(int)
df["home_wr"]  = df["home_team"].map(lambda x: stats.get(x, {}).get("win_rate", 0.45))
df["away_wr"]  = df["away_team"].map(lambda x: stats.get(x, {}).get("win_rate", 0.45))
df["home_ga"]  = df["home_team"].map(lambda x: stats.get(x, {}).get("goles_avg", 1.2))
df["away_ga"]  = df["away_team"].map(lambda x: stats.get(x, {}).get("goles_avg", 1.2))
df["home_gc"]  = df["home_team"].map(lambda x: stats.get(x, {}).get("goles_contra", 1.2))
df["away_gc"]  = df["away_team"].map(lambda x: stats.get(x, {}).get("goles_contra", 1.2))
df["home_fs"]  = df["home_team"].map(fifa_score)
df["away_fs"]  = df["away_team"].map(fifa_score)
df["wr_diff"]  = df["home_wr"]  - df["away_wr"]
df["ga_diff"]  = df["home_ga"]  - df["away_ga"]
df["fs_diff"]  = df["home_fs"]  - df["away_fs"]

features = [
    "elo_home", "elo_away", "elo_diff",   # ELO — el feature más importante
    "home_wr",  "away_wr",  "wr_diff",
    "home_ga",  "away_ga",  "ga_diff",
    "home_gc",  "away_gc",
    "home_fs",  "away_fs",  "fs_diff",
    "neutral",
]

X = df[features].fillna(elo_mean)
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Gradient Boosting — mejor que Random Forest para datos tabulares
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.multiclass import OneVsRestClassifier

modelo = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    random_state=42
)
modelo.fit(X_train, y_train)

print(f"\nAccuracy: {accuracy_score(y_test, modelo.predict(X_test)):.2%}")
print(classification_report(y_test, modelo.predict(X_test)))

# Guardar modelo, stats y ELO actual
with open("modelo.pkl", "wb") as f:
    pickle.dump(modelo, f)
with open("stats.pkl", "wb") as f:
    pickle.dump(stats, f)

# Guardar ELO actual por equipo para usarlo en app.py
elo_actual_dict = {eq: stats[eq]["elo_actual"] for eq in stats}
with open("elo_actual.pkl", "wb") as f:
    pickle.dump(elo_actual_dict, f)

print("\nmodelo.pkl, stats.pkl y elo_actual.pkl guardados.")
print(f"\nELO actual de algunos equipos:")
for eq in ["France","Spain","Argentina","Germany","Brazil","Curacao","Haiti"]:
    if eq in stats:
        print(f"  {eq}: {stats[eq]['elo_actual']:.0f}")