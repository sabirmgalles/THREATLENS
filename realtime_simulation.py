"""
realtime_simulation.py
-----------------------
Simule un pipeline temps réel:
  flux entrant -> preprocessing -> autoencoder (normal/suspect)
               -> si suspect: classifier (quel type d'attaque)
               -> décision + latence + alerte

En prod, remplace `stream_source()` par un vrai flux (Kafka topic,
sortie Zeek/Suricata en JSON, capture Scapy live, etc.)
"""

import time
import json
import joblib
import numpy as np
import pandas as pd

from data_generator import generate_dataset, FEATURES
from models import reconstruction_error

ALERT = "\033[38;5;203m[ALERTE]\033[0m"
OK = "\033[38;5;80m[OK]\033[0m"


def load_artifacts():
    ae = joblib.load("artifacts_autoencoder.pkl")
    clf = joblib.load("artifacts_classifier.pkl")
    scaler = joblib.load("artifacts_scaler.pkl")
    label_encoder = joblib.load("artifacts_label_encoder.pkl")
    with open("artifacts_threshold.json") as f:
        meta = json.load(f)
    return ae, clf, scaler, label_encoder, meta["threshold"]


def stream_source(n=25):
    """Simule un flux réseau temps réel (mélange normal + attaques)."""
    df = generate_dataset(n_normal=n * 3 // 4, n_attack_each=max(1, n // 16))
    df = df.sample(frac=1.0).reset_index(drop=True).head(n)
    for _, row in df.iterrows():
        yield row


def classify_flow(row, ae, clf, scaler, label_encoder, threshold):
    t0 = time.perf_counter()

    x = row[FEATURES].values.reshape(1, -1).astype(float)
    x_scaled = scaler.transform(x)

    err = reconstruction_error(ae, x_scaled)[0]
    is_suspect = err > threshold

    result = {
        "true_label": row["label"],
        "reconstruction_error": round(float(err), 4),
        "threshold": round(threshold, 4),
        "verdict": "normal",
        "attack_type": None,
        "confidence": None,
    }

    if is_suspect:
        proba = clf.predict_proba(x_scaled)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
        result["verdict"] = "attaquant" if pred_label != "normal" else "suspect_non_confirme"
        result["attack_type"] = pred_label
        result["confidence"] = round(float(proba[pred_idx]), 3)

    latency_ms = (time.perf_counter() - t0) * 1000
    result["latency_ms"] = round(latency_ms, 3)
    return result


def run_simulation(n_flows=25, delay=0.15):
    ae, clf, scaler, label_encoder, threshold = load_artifacts()
    print(f"Système démarré. Seuil d'anomalie = {threshold:.4f}\n")

    stats = {"total": 0, "attaquants_detectes": 0, "faux_positifs": 0, "faux_negatifs": 0}

    for i, row in enumerate(stream_source(n_flows), start=1):
        res = classify_flow(row, ae, clf, scaler, label_encoder, threshold)
        stats["total"] += 1

        truth_is_attack = res["true_label"] != "normal"
        predicted_attack = res["verdict"] == "attaquant"

        if predicted_attack:
            stats["attaquants_detectes"] += 1
        if predicted_attack and not truth_is_attack:
            stats["faux_positifs"] += 1
        if (not predicted_attack) and truth_is_attack:
            stats["faux_negatifs"] += 1

        tag = ALERT if predicted_attack else OK
        detail = f"type={res['attack_type']} (conf={res['confidence']})" if predicted_attack else ""
        print(
            f"[flux #{i:03d}] {tag} verdict={res['verdict']:<20} "
            f"err={res['reconstruction_error']:<8} lat={res['latency_ms']}ms  {detail}"
            f"   (vérité terrain: {res['true_label']})"
        )
        time.sleep(delay)

    print("\n=== Résumé de session ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_simulation(n_flows=30, delay=0.1)
