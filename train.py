"""
train.py
--------
Pipeline complet d'entraînement:
1. Génère (ou charge) le dataset
2. Prépare les features
3. Entraîne l'autoencoder (détection d'anomalie) sur le trafic normal
4. Calcule le seuil d'anomalie
5. Entraîne le classifier multi-classes (type d'attaque)
6. Évalue les deux modèles
7. Sauvegarde tout (modèles + scaler + label encoder + seuil)
"""

import json
import joblib
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_fscore_support
)

from data_generator import generate_dataset, FEATURES
from preprocessing import build_preprocessors, split_data, save_preprocessors
from models import (
    build_autoencoder, train_autoencoder, reconstruction_error,
    compute_threshold, build_classifier
)


def section(title):
    print(f"\033[38;5;179m=== {title} ===\033[0m")


def main():
    section("1. Génération du dataset")
    df = generate_dataset(n_normal=6000, n_attack_each=800)
    print(df["label"].value_counts(), "\n")

    section("2. Préprocessing")
    X, y_multi, y_binary, scaler, label_encoder = build_preprocessors(df)
    X_train, X_test, ym_train, ym_test, yb_train, yb_test = split_data(
        X, y_multi, y_binary
    )

    section("3. Entraînement Autoencoder (anomaly detection)")
    # L'autoencoder n'apprend QUE sur du trafic normal (pas besoin de labels d'attaque)
    X_train_normal = X_train[yb_train == 0]
    ae = build_autoencoder(input_dim=X.shape[1])
    train_autoencoder(ae, X_train_normal)

    err_train_normal = reconstruction_error(ae, X_train_normal)
    threshold = compute_threshold(err_train_normal, percentile=97.0)
    print(f"Seuil d'anomalie (reconstruction error): {threshold:.4f}")

    err_test = reconstruction_error(ae, X_test)
    ae_pred_attack = (err_test > threshold).astype(int)

    auc = roc_auc_score(yb_test, err_test)
    p, r, f1, _ = precision_recall_fscore_support(
        yb_test, ae_pred_attack, average="binary"
    )
    print(f"Autoencoder -> AUC: {auc:.3f} | Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f}")
    print(confusion_matrix(yb_test, ae_pred_attack), "\n")

    section("4. Entraînement Classifier (type d'attaque)")
    clf = build_classifier()
    clf.fit(X_train, ym_train)
    ym_pred = clf.predict(X_test)
    print(classification_report(
        ym_test, ym_pred, target_names=label_encoder.classes_
    ))

    section("5. Sauvegarde des artefacts")
    joblib.dump(ae, "artifacts_autoencoder.pkl")
    joblib.dump(clf, "artifacts_classifier.pkl")
    save_preprocessors(scaler, label_encoder)
    with open("artifacts_threshold.json", "w") as f:
        json.dump({"threshold": threshold, "features": FEATURES}, f, indent=2)

    print("Terminé. Fichiers générés:")
    print(" - artifacts_autoencoder.pkl")
    print(" - artifacts_classifier.pkl")
    print(" - artifacts_scaler.pkl")
    print(" - artifacts_label_encoder.pkl")
    print(" - artifacts_threshold.json")


if __name__ == "__main__":
    main()
