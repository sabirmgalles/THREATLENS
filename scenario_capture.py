"""
scenario_capture.py
--------------------
Simule un scénario réaliste: trafic normal en continu, puis une rafale
d'attaque (DDoS), puis un scan de ports, puis des tentatives brute-force,
puis retour au normal. Capture chaque décision + sauvegarde un log JSON
+ les données pour visualisation.
"""
import json
import time
import joblib
import numpy as np
import pandas as pd

from data_generator import _normal_flow, _dos_flow, _probe_flow, _brute_force_flow, _r2u_flow, FEATURES
from models import reconstruction_error

def load_artifacts():
    ae = joblib.load("artifacts_autoencoder.pkl")
    clf = joblib.load("artifacts_classifier.pkl")
    scaler = joblib.load("artifacts_scaler.pkl")
    label_encoder = joblib.load("artifacts_label_encoder.pkl")
    with open("artifacts_threshold.json") as f:
        meta = json.load(f)
    return ae, clf, scaler, label_encoder, meta["threshold"]

def build_scenario():
    """Construit une timeline réaliste d'événements réseau."""
    segments = []
    segments.append(("normal", _normal_flow(15)))
    segments.append(("dos", _dos_flow(8)))          # rafale DDoS
    segments.append(("normal", _normal_flow(6)))
    segments.append(("probe", _probe_flow(6)))       # scan de ports
    segments.append(("normal", _normal_flow(5)))
    segments.append(("brute_force", _brute_force_flow(7)))  # tentatives login
    segments.append(("normal", _normal_flow(8)))
    segments.append(("r2u", _r2u_flow(4)))           # exfiltration
    segments.append(("normal", _normal_flow(10)))

    frames = []
    for label, df in segments:
        df = df.copy()
        df["label"] = label
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    return full

def run_capture():
    ae, clf, scaler, label_encoder, threshold = load_artifacts()
    df = build_scenario()

    print(f"=== CAPTURE SCENARIO ({len(df)} flux, seuil={threshold:.4f}) ===\n")
    log = []
    for i, row in df.iterrows():
        t0 = time.perf_counter()
        x = row[FEATURES].values.reshape(1, -1).astype(float)
        x_scaled = scaler.transform(x)
        err = reconstruction_error(ae, x_scaled)[0]
        is_suspect = err > threshold

        verdict = "normal"
        attack_type = None
        confidence = None
        if is_suspect:
            proba = clf.predict_proba(x_scaled)[0]
            idx = int(np.argmax(proba))
            pred_label = label_encoder.inverse_transform([idx])[0]
            verdict = "attaquant" if pred_label != "normal" else "suspect_non_confirme"
            attack_type = pred_label
            confidence = round(float(proba[idx]), 3)

        lat = round((time.perf_counter() - t0) * 1000, 3)
        tag = "\033[38;5;203m[ALERTE]\033[0m" if verdict == "attaquant" else "\033[38;5;80m[OK]    \033[0m"
        detail = f"-> {attack_type} (conf={confidence})" if attack_type else ""
        print(f"t={i:03d} {tag} err={err:6.3f} lat={lat:5.2f}ms  verite={row['label']:<12} {detail}")

        log.append({
            "t": int(i), "true_label": row["label"], "verdict": verdict,
            "attack_type": attack_type, "confidence": confidence,
            "reconstruction_error": round(float(err), 4), "latency_ms": lat,
        })
        time.sleep(0.03)

    with open("capture_log.json", "w") as f:
        json.dump({"threshold": threshold, "events": log}, f, indent=2, ensure_ascii=False)

    detected = sum(1 for e in log if e["verdict"] == "attaquant")
    actual_attacks = sum(1 for e in log if e["true_label"] != "normal")
    print(f"\n=== Résumé: {detected} alertes / {actual_attacks} attaques réelles sur {len(log)} flux ===")
    print("Log complet sauvegardé -> capture_log.json")

if __name__ == "__main__":
    run_capture()
