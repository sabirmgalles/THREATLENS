"""
train_realistic.py
====================
Entraîne le pipeline sur une répartition de classes CALQUÉE sur les vraies
proportions NSL-KDD (très déséquilibrée : u2r/r2l sont rarissimes) au lieu
du jeu synthétique équilibré utilisé jusqu'ici (train.py). Montre l'écart
honnête de performance — les classes minoritaires deviennent quasi
indétectables avec aussi peu d'exemples, exactement comme dans la vraie
littérature IDS sur NSL-KDD.
"""

import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support, confusion_matrix

from data_generator import generate_dataset_realistic, FEATURES
from preprocessing import build_preprocessors, split_data
from models import build_autoencoder, train_autoencoder, reconstruction_error, compute_threshold, build_classifier


def main():
    print("=== Génération (répartition réaliste NSL-KDD) ===")
    df = generate_dataset_realistic(total_n=10000)
    print(df["label"].value_counts())
    print(f"\n-> normal={df['label'].eq('normal').mean():.1%}, le reste = attaques rares\n")

    X, y_multi, y_binary, scaler, label_encoder = build_preprocessors(df)
    X_train, X_test, ym_train, ym_test, yb_train, yb_test = split_data(X, y_multi, y_binary, test_size=0.3)

    print("=== Autoencoder ===")
    X_train_normal = X_train[yb_train == 0]
    ae = build_autoencoder(input_dim=X.shape[1])
    train_autoencoder(ae, X_train_normal)
    err_train = reconstruction_error(ae, X_train_normal)
    threshold = compute_threshold(err_train, percentile=95.0)
    err_test = reconstruction_error(ae, X_test)
    pred = (err_test > threshold).astype(int)
    auc = roc_auc_score(yb_test, err_test)
    p, r, f1, _ = precision_recall_fscore_support(yb_test, pred, average="binary")
    print(f"Seuil: {threshold:.4f} | AUC: {auc:.3f} | Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f}")
    print(confusion_matrix(yb_test, pred))

    print("\n=== Classifieur multi-classes (le vrai test — classes rares en test) ===")
    clf = build_classifier()
    clf.fit(X_train, ym_train)
    ym_pred = clf.predict(X_test)
    print(classification_report(ym_test, ym_pred, target_names=label_encoder.classes_, zero_division=0))

    print("⚠ Compare ce rapport à celui de train.py (data équilibrée) : le F1 sur")
    print("  'brute_force' (≈r2l) et 'r2u' (≈u2r) doit être nettement plus bas ici —")
    print("  c'est le comportement ATTENDU et documenté sur NSL-KDD réel : les")
    print("  classes rares sont structurellement difficiles à apprendre.")


if __name__ == "__main__":
    main()
