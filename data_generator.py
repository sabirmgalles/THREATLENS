"""
data_generator.py
------------------
Génère un dataset synthétique de flux réseau (features style NSL-KDD/CICIDS)
avec labels: normal, dos, probe, brute_force, r2u (remote-to-user).

En production, remplace cette étape par une vraie capture (Zeek/Suricata/pcap)
ou un dataset réel (NSL-KDD, CICIDS2017, UNSW-NB15).
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

FEATURES = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment",
    "urgent", "count", "srv_count", "serror_rate", "rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "packet_rate",
    "avg_packet_size", "syn_flag_ratio", "unique_ports_contacted",
]

LABELS = ["normal", "dos", "probe", "brute_force", "r2u"]


def _normal_flow(n):
    return pd.DataFrame({
        "duration": RNG.exponential(2.0, n),
        "src_bytes": RNG.normal(500, 150, n).clip(0),
        "dst_bytes": RNG.normal(800, 200, n).clip(0),
        "wrong_fragment": RNG.poisson(0.01, n),
        "urgent": RNG.poisson(0.001, n),
        "count": RNG.poisson(5, n),
        "srv_count": RNG.poisson(5, n),
        "serror_rate": RNG.beta(1, 20, n),
        "rerror_rate": RNG.beta(1, 20, n),
        "same_srv_rate": RNG.beta(8, 2, n),
        "diff_srv_rate": RNG.beta(2, 8, n),
        "srv_diff_host_rate": RNG.beta(2, 8, n),
        "dst_host_count": RNG.poisson(10, n),
        "dst_host_srv_count": RNG.poisson(10, n),
        "packet_rate": RNG.normal(20, 5, n).clip(0),
        "avg_packet_size": RNG.normal(600, 100, n).clip(0),
        "syn_flag_ratio": RNG.beta(2, 8, n),
        "unique_ports_contacted": RNG.poisson(2, n),
    })


def _dos_flow(n):
    df = _normal_flow(n)
    df["count"] = RNG.poisson(400, n)
    df["srv_count"] = RNG.poisson(400, n)
    df["packet_rate"] = RNG.normal(500, 100, n).clip(0)
    df["syn_flag_ratio"] = RNG.beta(8, 2, n)
    df["serror_rate"] = RNG.beta(15, 2, n)
    df["src_bytes"] = RNG.normal(60, 20, n).clip(0)
    return df


def _probe_flow(n):
    df = _normal_flow(n)
    df["unique_ports_contacted"] = RNG.poisson(60, n)
    df["diff_srv_rate"] = RNG.beta(8, 2, n)
    df["dst_host_count"] = RNG.poisson(80, n)
    df["duration"] = RNG.exponential(0.2, n)
    df["src_bytes"] = RNG.normal(40, 10, n).clip(0)
    return df


def _brute_force_flow(n):
    df = _normal_flow(n)
    df["count"] = RNG.poisson(150, n)
    df["rerror_rate"] = RNG.beta(10, 2, n)
    df["duration"] = RNG.exponential(0.5, n)
    df["same_srv_rate"] = RNG.beta(9, 1, n)
    df["dst_host_srv_count"] = RNG.poisson(150, n)
    return df


def _r2u_flow(n):
    df = _normal_flow(n)
    df["src_bytes"] = RNG.normal(3000, 800, n).clip(0)
    df["urgent"] = RNG.poisson(0.5, n)
    df["wrong_fragment"] = RNG.poisson(0.3, n)
    df["duration"] = RNG.exponential(8.0, n)
    return df


def generate_dataset(n_normal=6000, n_attack_each=800, shuffle=True):
    parts = [
        (_normal_flow(n_normal), "normal"),
        (_dos_flow(n_attack_each), "dos"),
        (_probe_flow(n_attack_each), "probe"),
        (_brute_force_flow(n_attack_each), "brute_force"),
        (_r2u_flow(n_attack_each), "r2u"),
    ]
    dfs = []
    for df, label in parts:
        df = df.copy()
        df["label"] = label
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    if shuffle:
        full = full.sample(frac=1.0, random_state=42).reset_index(drop=True)
    full["is_attack"] = (full["label"] != "normal").astype(int)
    return full


# Proportions réelles observées dans NSL-KDD (KDDTrain+, 125973 enregistrements) :
# normal 53.45% | dos 36.45% | probe 9.25% | r2l 0.75% | u2r 0.04%
# (Tavallaee et al. 2009 — voir README). Notre générateur synthétique était
# jusqu'ici équilibré (classes ~égales), ce qui ne reflète pas un vrai réseau :
# les attaques rares (u2r/r2l) sont justement les plus dures à détecter parce
# qu'un modèle n'en voit presque jamais pendant l'entraînement.
REAL_CLASS_RATIOS = {
    "normal": 0.5345, "dos": 0.3645, "probe": 0.0925,
    "brute_force": 0.0075,  # équivalent r2l
    "r2u": 0.0004,          # équivalent u2r
}


def generate_dataset_realistic(total_n=6000, shuffle=True, min_per_class=5):
    """Version calibrée sur la répartition réelle des classes NSL-KDD —
    beaucoup plus dure pour un classifieur (classes minoritaires très rares),
    donc plus représentative d'un déploiement réel qu'un jeu équilibré."""
    counts = {k: max(min_per_class, round(total_n * ratio)) for k, ratio in REAL_CLASS_RATIOS.items()}
    parts = [
        (_normal_flow(counts["normal"]), "normal"),
        (_dos_flow(counts["dos"]), "dos"),
        (_probe_flow(counts["probe"]), "probe"),
        (_brute_force_flow(counts["brute_force"]), "brute_force"),
        (_r2u_flow(counts["r2u"]), "r2u"),
    ]
    dfs = []
    for df, label in parts:
        df = df.copy()
        df["label"] = label
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    if shuffle:
        full = full.sample(frac=1.0, random_state=42).reset_index(drop=True)
    full["is_attack"] = (full["label"] != "normal").astype(int)
    return full


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("network_traffic.csv", index=False)
    print(f"Dataset généré: {df.shape[0]} lignes, {df.shape[1]} colonnes")
    print(df["label"].value_counts())
