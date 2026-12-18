"""
deep_ids_tensorflow.py
========================
Modèle COMPLET de détection d'intrusion en deep learning (TensorFlow/Keras).

Architecture (hybride, 2 réseaux) :
  1. Deep Autoencoder (Dense, symétrique, Dropout+BatchNorm)
     -> entraîné UNIQUEMENT sur trafic normal
     -> détecte les anomalies via l'erreur de reconstruction
     -> repère des attaques jamais vues (zero-day-like)

  2. LSTM Classifier (séquentiel)
     -> traite une FENÊTRE de N flux consécutifs (pas un flux isolé)
     -> capture les patterns temporels (ex: montée progressive d'un scan,
        brute-force étalé, DoS qui s'intensifie)
     -> prédit le type d'attaque : dos / probe / brute_force / r2u / normal

Prérequis (à installer en local, PAS dans ce container) :
    pip install tensorflow scikit-learn pandas numpy joblib

Usage :
    python3 deep_ids_tensorflow.py --mode train
    python3 deep_ids_tensorflow.py --mode realtime
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
import joblib

from data_generator import generate_dataset, FEATURES
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers

SEQ_LEN = 10          # taille de la fenêtre temporelle pour le LSTM
N_FEATURES = len(FEATURES)


# ----------------------------------------------------------------------
# 1. DONNEES
# ----------------------------------------------------------------------
def prepare_data():
    df = generate_dataset(n_normal=8000, n_attack_each=1200)

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES].values)

    label_encoder = LabelEncoder()
    y_multi = label_encoder.fit_transform(df["label"].values)
    y_binary = df["is_attack"].values

    return df, X, y_multi, y_binary, scaler, label_encoder


def make_sequences(X, y_multi, seq_len=SEQ_LEN):
    """Transforme les flux plats en fenêtres glissantes pour le LSTM.
    Le label de la séquence = label du dernier flux de la fenêtre."""
    n = len(X) - seq_len + 1
    X_seq = np.zeros((n, seq_len, X.shape[1]), dtype=np.float32)
    y_seq = np.zeros(n, dtype=np.int64)
    for i in range(n):
        X_seq[i] = X[i:i + seq_len]
        y_seq[i] = y_multi[i + seq_len - 1]
    return X_seq, y_seq


# ----------------------------------------------------------------------
# 2. MODELES
# ----------------------------------------------------------------------
def build_deep_autoencoder(input_dim):
    inputs = layers.Input(shape=(input_dim,), name="flow_features")

    # Encoder
    x = layers.Dense(32, activation="relu",
                      kernel_regularizer=regularizers.l2(1e-5))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.15)(x)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    bottleneck = layers.Dense(6, activation="relu", name="bottleneck")(x)

    # Decoder
    x = layers.Dense(16, activation="relu")(bottleneck)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.15)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction")(x)

    autoencoder = models.Model(inputs, outputs, name="deep_autoencoder")
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return autoencoder


def build_lstm_classifier(seq_len, n_features, n_classes):
    inputs = layers.Input(shape=(seq_len, n_features), name="flow_sequence")

    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    clf = models.Model(inputs, outputs, name="lstm_classifier")
    clf.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return clf


# ----------------------------------------------------------------------
# 3. ENTRAINEMENT
# ----------------------------------------------------------------------
def train_all():
    print("=== Préparation des données ===")
    df, X, y_multi, y_binary, scaler, label_encoder = prepare_data()

    X_train, X_test, ym_train, ym_test, yb_train, yb_test = train_test_split(
        X, y_multi, y_binary, test_size=0.25, random_state=42, stratify=y_multi
    )

    # --- Autoencoder : entraîné sur normal uniquement ---
    print("\n=== Entraînement Deep Autoencoder ===")
    X_train_normal = X_train[yb_train == 0]
    ae = build_deep_autoencoder(X.shape[1])
    ae.fit(
        X_train_normal, X_train_normal,
        epochs=100, batch_size=64, validation_split=0.1, verbose=0,
        callbacks=[callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
    )

    recon_train = ae.predict(X_train_normal, verbose=0)
    err_train = np.mean((X_train_normal - recon_train) ** 2, axis=1)
    threshold = float(np.percentile(err_train, 97.0))

    recon_test = ae.predict(X_test, verbose=0)
    err_test = np.mean((X_test - recon_test) ** 2, axis=1)
    ae_pred = (err_test > threshold).astype(int)

    auc = roc_auc_score(yb_test, err_test)
    print(f"Seuil: {threshold:.4f} | AUC: {auc:.3f}")
    print(confusion_matrix(yb_test, ae_pred))

    # --- LSTM classifier : sur séquences ---
    print("\n=== Entraînement LSTM Classifier (séquentiel) ===")
    X_seq, y_seq = make_sequences(X, y_multi, SEQ_LEN)
    Xs_train, Xs_test, ys_train, ys_test = train_test_split(
        X_seq, y_seq, test_size=0.25, random_state=42, stratify=y_seq
    )

    clf = build_lstm_classifier(SEQ_LEN, N_FEATURES, len(label_encoder.classes_))
    clf.fit(
        Xs_train, ys_train,
        epochs=40, batch_size=64, validation_split=0.1, verbose=0,
        callbacks=[callbacks.EarlyStopping(patience=8, restore_best_weights=True)],
    )

    ys_pred = np.argmax(clf.predict(Xs_test, verbose=0), axis=1)
    print(classification_report(ys_test, ys_pred, target_names=label_encoder.classes_))

    # --- Sauvegarde ---
    print("\n=== Sauvegarde ===")
    ae.save("tf_autoencoder.keras")
    clf.save("tf_lstm_classifier.keras")
    joblib.dump(scaler, "tf_scaler.pkl")
    joblib.dump(label_encoder, "tf_label_encoder.pkl")
    with open("tf_threshold.json", "w") as f:
        json.dump({"threshold": threshold, "seq_len": SEQ_LEN}, f, indent=2)
    print("Modèles sauvegardés: tf_autoencoder.keras, tf_lstm_classifier.keras")


# ----------------------------------------------------------------------
# 4. INFERENCE TEMPS REEL (fenêtre glissante)
# ----------------------------------------------------------------------
class RealTimeIDS:
    """Maintient une fenêtre glissante des N derniers flux d'une source
    (ex: par IP) et classifie en continu au fur et à mesure des arrivées."""

    def __init__(self, seq_len=SEQ_LEN):
        self.ae = tf.keras.models.load_model("tf_autoencoder.keras")
        self.clf = tf.keras.models.load_model("tf_lstm_classifier.keras")
        self.scaler = joblib.load("tf_scaler.pkl")
        self.label_encoder = joblib.load("tf_label_encoder.pkl")
        with open("tf_threshold.json") as f:
            meta = json.load(f)
        self.threshold = meta["threshold"]
        self.seq_len = seq_len
        self.buffer = []  # fenêtre glissante des flux scalés

    def push_flow(self, flow_row):
        t0 = time.perf_counter()
        x = flow_row[FEATURES].values.reshape(1, -1).astype(float)
        x_scaled = self.scaler.transform(x)[0]

        # Anomalie sur le flux individuel
        recon = self.ae.predict(x_scaled.reshape(1, -1), verbose=0)
        err = float(np.mean((x_scaled - recon[0]) ** 2))
        is_suspect = err > self.threshold

        self.buffer.append(x_scaled)
        if len(self.buffer) > self.seq_len:
            self.buffer.pop(0)

        result = {
            "true_label": flow_row["label"],
            "reconstruction_error": round(err, 4),
            "verdict": "normal",
            "attack_type": None,
            "confidence": None,
        }

        # Classification séquentielle dès que le buffer est plein
        if is_suspect and len(self.buffer) == self.seq_len:
            seq = np.array(self.buffer).reshape(1, self.seq_len, N_FEATURES)
            proba = self.clf.predict(seq, verbose=0)[0]
            idx = int(np.argmax(proba))
            label = self.label_encoder.inverse_transform([idx])[0]
            result["verdict"] = "attaquant" if label != "normal" else "suspect_non_confirme"
            result["attack_type"] = label
            result["confidence"] = round(float(proba[idx]), 3)
        elif is_suspect:
            result["verdict"] = "suspect_buffer_incomplet"

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result


def run_realtime_demo(n=40):
    ids = RealTimeIDS()
    df = generate_dataset(n_normal=n, n_attack_each=max(2, n // 8))
    df = df.sample(frac=1.0).reset_index(drop=True).head(n)

    for i, row in df.iterrows():
        res = ids.push_flow(row)
        tag = "[ALERTE]" if res["verdict"] == "attaquant" else "[OK]"
        print(f"#{i:03d} {tag} verdict={res['verdict']:<22} "
              f"err={res['reconstruction_error']} lat={res['latency_ms']}ms "
              f"type={res['attack_type']} (vérité: {res['true_label']})")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "realtime"], default="train")
    args = parser.parse_args()

    if args.mode == "train":
        train_all()
    else:
        run_realtime_demo()
