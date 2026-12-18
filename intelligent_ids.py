"""
intelligent_ids.py
====================
Version "intelligente" et complète du système IDS (TensorFlow/Keras).

Ce qui la rend plus intelligente que la version précédente :

1. ARCHITECTURE HYBRIDE CNN + LSTM + ATTENTION
   - CNN1D : extrait des motifs locaux dans la fenêtre de flux
   - LSTM  : capture les dépendances temporelles longues
   - Attention : pondère automatiquement quels timesteps de la fenêtre
     comptent le plus dans la décision (interprétable + performant)

2. SEUIL ADAPTATIF (pas fixe)
   - Le seuil d'anomalie est recalculé en continu par moyenne mobile
     exponentielle (EMA) sur l'erreur de reconstruction du trafic confirmé
     normal -> le système s'adapte si le trafic "normal" légitime évolue
     (nouveaux usages, nouvelle appli...), sans réentraînement complet.

3. DECISION ENSEMBLE
   - La décision finale ne dépend pas d'un seul modèle : on combine
     le score d'anomalie (autoencoder) et la confiance du classifieur
     (CNN+LSTM+Attention) avec une moyenne pondérée -> plus robuste
     qu'un seul modèle, réduit les faux positifs isolés.

4. EXPLICABILITE (par perturbation)
   - Pour chaque alerte, le système indique quelles features ont le plus
     contribué à la décision (utile pour un analyste SOC qui doit
     comprendre "pourquoi" avant d'agir).

Prérequis : pip install tensorflow scikit-learn pandas numpy joblib
Usage     : python3 intelligent_ids.py --mode train
            python3 intelligent_ids.py --mode realtime
"""

import argparse
import json
import time
from collections import deque

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from data_generator import generate_dataset, FEATURES

SEQ_LEN = 10
N_FEATURES = len(FEATURES)


# ======================================================================
# 1. DONNEES
# ======================================================================
def prepare_data():
    df = generate_dataset(n_normal=9000, n_attack_each=1300)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES].values)
    label_encoder = LabelEncoder()
    y_multi = label_encoder.fit_transform(df["label"].values)
    y_binary = df["is_attack"].values
    return df, X, y_multi, y_binary, scaler, label_encoder


def make_sequences(X, y_multi, seq_len=SEQ_LEN):
    n = len(X) - seq_len + 1
    X_seq = np.zeros((n, seq_len, X.shape[1]), dtype=np.float32)
    y_seq = np.zeros(n, dtype=np.int64)
    for i in range(n):
        X_seq[i] = X[i:i + seq_len]
        y_seq[i] = y_multi[i + seq_len - 1]
    return X_seq, y_seq


# ======================================================================
# 2. MODELE : Deep Autoencoder (inchangé dans l'esprit, sert de baseline)
# ======================================================================
def build_autoencoder(input_dim):
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(32, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(16, activation="relu")(x)
    bottleneck = layers.Dense(6, activation="relu")(x)
    x = layers.Dense(16, activation="relu")(bottleneck)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(input_dim, activation="linear")(x)
    ae = models.Model(inputs, outputs, name="autoencoder")
    ae.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return ae


# ======================================================================
# 3. MODELE : CNN + LSTM + Attention
# ======================================================================
class TemporalAttention(layers.Layer):
    """Couche d'attention simple : apprend un poids par timestep de la
    séquence, puis calcule une somme pondérée. Les poids sont récupérables
    pour l'explicabilité (quels flux de la fenêtre ont pesé le plus)."""

    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.W = self.add_weight(
            name="att_W", shape=(input_shape[-1], self.units),
            initializer="glorot_uniform", trainable=True,
        )
        self.v = self.add_weight(
            name="att_v", shape=(self.units, 1),
            initializer="glorot_uniform", trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        # inputs: (batch, timesteps, features)
        score = tf.tanh(tf.tensordot(inputs, self.W, axes=1))       # (b, t, units)
        score = tf.tensordot(score, self.v, axes=1)                  # (b, t, 1)
        weights = tf.nn.softmax(tf.squeeze(score, -1), axis=1)       # (b, t)
        weighted = inputs * tf.expand_dims(weights, -1)              # (b, t, f)
        context = tf.reduce_sum(weighted, axis=1)                    # (b, f)
        return context, weights


def build_cnn_lstm_attention(seq_len, n_features, n_classes):
    inputs = layers.Input(shape=(seq_len, n_features), name="flow_window")

    # CNN : motifs locaux (ex: pic isolé sur 2-3 flux consécutifs)
    x = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(x)

    # LSTM bidirectionnel : dépendances temporelles dans les deux sens
    x = layers.Bidirectional(layers.LSTM(48, return_sequences=True))(x)
    x = layers.Dropout(0.25)(x)

    # Attention : pondère les timesteps
    context, att_weights = TemporalAttention(units=32, name="temporal_attention")(x)

    x = layers.Dense(32, activation="relu")(context)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="class_output")(x)

    clf = models.Model(inputs, outputs, name="cnn_lstm_attention")
    clf.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Modèle annexe qui expose aussi les poids d'attention (pour l'explicabilité)
    explainer = models.Model(inputs, [outputs, att_weights], name="cnn_lstm_attention_explainer")
    return clf, explainer


# ======================================================================
# 4. SEUIL ADAPTATIF
# ======================================================================
class AdaptiveThreshold:
    """Seuil recalculé en continu par EMA sur l'erreur de reconstruction
    du trafic jugé normal. alpha faible = adaptation lente et stable,
    alpha élevé = réagit vite mais plus sensible au bruit.

    Mitigations contre le poisoning (dérive lente forcée par un attaquant
    patient — voir adversarial_robustness_test.py, scénario 3) :
    - plafond dur : le seuil ne dépasse jamais initial_threshold * hard_cap_multiplier
    - alerte de dérive : si le seuil grimpe de plus de drift_alert_pct sur une
      fenêtre de drift_alert_window mises à jour, drift_flagged passe à True
      pour signaler une revue humaine (le système continue de fonctionner,
      il signale juste que sa propre baseline a bougé de façon suspecte).
    """

    def __init__(self, initial_threshold, alpha=0.02, margin_std=3.0,
                 hard_cap_multiplier=1.3, drift_alert_pct=0.20, drift_alert_window=50):
        self.mean = initial_threshold / margin_std  # estimation grossière initiale
        self.var = (initial_threshold / margin_std) ** 2
        self.alpha = alpha
        self.margin_std = margin_std
        self.initial_threshold = initial_threshold
        self.hard_cap = initial_threshold * hard_cap_multiplier
        self.threshold = initial_threshold
        self.drift_alert_pct = drift_alert_pct
        self.drift_alert_window = drift_alert_window
        self._history = [initial_threshold]
        self.drift_flagged = False

    def update(self, error, was_confirmed_normal):
        if not was_confirmed_normal:
            return self.threshold  # on n'apprend que sur du trafic sûr
        self.mean = (1 - self.alpha) * self.mean + self.alpha * error
        self.var = (1 - self.alpha) * self.var + self.alpha * (error - self.mean) ** 2
        std = np.sqrt(max(self.var, 1e-8))
        raw_threshold = float(self.mean + self.margin_std * std)
        self.threshold = min(raw_threshold, self.hard_cap)

        self._history.append(self.threshold)
        if len(self._history) > self.drift_alert_window:
            self._history.pop(0)
        drift = (self._history[-1] - self._history[0]) / max(self._history[0], 1e-9)
        if drift > self.drift_alert_pct:
            self.drift_flagged = True
        return self.threshold


# ======================================================================
# 5. ENTRAINEMENT
# ======================================================================
def train_all():
    print("=== Préparation des données ===")
    df, X, y_multi, y_binary, scaler, label_encoder = prepare_data()
    X_train, X_test, ym_train, ym_test, yb_train, yb_test = train_test_split(
        X, y_multi, y_binary, test_size=0.25, random_state=42, stratify=y_multi
    )

    print("\n=== Autoencoder ===")
    X_train_normal = X_train[yb_train == 0]
    ae = build_autoencoder(X.shape[1])
    ae.fit(X_train_normal, X_train_normal, epochs=100, batch_size=64,
           validation_split=0.1, verbose=0,
           callbacks=[callbacks.EarlyStopping(patience=10, restore_best_weights=True)])

    err_train = np.mean((X_train_normal - ae.predict(X_train_normal, verbose=0)) ** 2, axis=1)
    threshold0 = float(np.percentile(err_train, 97.0))
    err_test = np.mean((X_test - ae.predict(X_test, verbose=0)) ** 2, axis=1)
    print(f"Seuil initial: {threshold0:.4f} | AUC: {roc_auc_score(yb_test, err_test):.3f}")

    print("\n=== CNN + LSTM + Attention ===")
    X_seq, y_seq = make_sequences(X, y_multi, SEQ_LEN)
    Xs_train, Xs_test, ys_train, ys_test = train_test_split(
        X_seq, y_seq, test_size=0.25, random_state=42, stratify=y_seq
    )
    clf, explainer = build_cnn_lstm_attention(SEQ_LEN, N_FEATURES, len(label_encoder.classes_))
    clf.fit(Xs_train, ys_train, epochs=40, batch_size=64, validation_split=0.1, verbose=0,
            callbacks=[callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
    ys_pred = np.argmax(clf.predict(Xs_test, verbose=0), axis=1)
    print(classification_report(ys_test, ys_pred, target_names=label_encoder.classes_))

    print("\n=== Sauvegarde ===")
    ae.save("intel_autoencoder.keras")
    clf.save("intel_classifier.keras")
    explainer.save("intel_explainer.keras")
    joblib.dump(scaler, "intel_scaler.pkl")
    joblib.dump(label_encoder, "intel_label_encoder.pkl")
    with open("intel_threshold.json", "w") as f:
        json.dump({"threshold": threshold0, "seq_len": SEQ_LEN}, f, indent=2)
    print("OK -> intel_autoencoder.keras, intel_classifier.keras, intel_explainer.keras")


# ======================================================================
# 6. SYSTEME TEMPS REEL INTELLIGENT (ensemble + seuil adaptatif + explicabilité)
# ======================================================================
class IntelligentIDS:
    def __init__(self, seq_len=SEQ_LEN, ensemble_weight=0.5):
        self.ae = tf.keras.models.load_model("intel_autoencoder.keras")
        self.explainer = tf.keras.models.load_model(
            "intel_explainer.keras", custom_objects={"TemporalAttention": TemporalAttention}
        )
        self.scaler = joblib.load("intel_scaler.pkl")
        self.label_encoder = joblib.load("intel_label_encoder.pkl")
        with open("intel_threshold.json") as f:
            meta = json.load(f)
        self.seq_len = seq_len
        self.buffer = deque(maxlen=seq_len)
        self.adaptive = AdaptiveThreshold(meta["threshold"])
        self.w = ensemble_weight  # poids autoencoder vs classifieur dans la décision finale

    def explain(self, x_scaled_single, top_k=3):
        """Importance des features par perturbation : on met chaque feature
        à zéro (valeur moyenne du scaler = 0 après standardisation) une par
        une et on mesure l'impact sur l'erreur de reconstruction."""
        base_err = np.mean((x_scaled_single - self.ae.predict(
            x_scaled_single.reshape(1, -1), verbose=0)[0]) ** 2)
        impacts = []
        for i, fname in enumerate(FEATURES):
            perturbed = x_scaled_single.copy()
            perturbed[i] = 0.0
            err_p = np.mean((perturbed - self.ae.predict(
                perturbed.reshape(1, -1), verbose=0)[0]) ** 2)
            impacts.append((fname, float(base_err - err_p)))
        impacts.sort(key=lambda t: abs(t[1]), reverse=True)
        return impacts[:top_k]

    def push_flow(self, row, ground_truth_known=False):
        t0 = time.perf_counter()
        x = row[FEATURES].values.reshape(1, -1).astype(float)
        x_scaled = self.scaler.transform(x)[0]

        recon = self.ae.predict(x_scaled.reshape(1, -1), verbose=0)[0]
        ae_err = float(np.mean((x_scaled - recon) ** 2))
        ae_score = min(ae_err / max(self.adaptive.threshold, 1e-6), 3.0) / 3.0  # normalisé 0..1

        self.buffer.append(x_scaled)

        clf_conf, pred_label = 0.0, "normal"
        att_weights = None
        if len(self.buffer) == self.seq_len:
            seq = np.array(self.buffer).reshape(1, self.seq_len, N_FEATURES)
            proba, att_weights = self.explainer.predict(seq, verbose=0)
            idx = int(np.argmax(proba[0]))
            pred_label = self.label_encoder.inverse_transform([idx])[0]
            clf_conf = float(proba[0][idx]) if pred_label != "normal" else 0.0

        # Décision ensemble : combinaison pondérée du score d'anomalie et
        # de la confiance du classifieur (les deux doivent converger)
        final_score = self.w * ae_score + (1 - self.w) * clf_conf
        verdict = "attaquant" if final_score > 0.5 and pred_label != "normal" else \
                  ("suspect" if ae_err > self.adaptive.threshold else "normal")

        # Seuil adaptatif : on ne met à jour QUE si le flux est confirmé normal
        # (soit par vérité terrain en test, soit par décision "normal" en prod)
        confirmed_normal = (ground_truth_known and row.get("label") == "normal") or \
                            (not ground_truth_known and verdict == "normal")
        new_threshold = self.adaptive.update(ae_err, confirmed_normal)

        result = {
            "true_label": row.get("label"),
            "verdict": verdict,
            "attack_type": pred_label if verdict == "attaquant" else None,
            "ae_error": round(ae_err, 4),
            "ensemble_score": round(final_score, 3),
            "adaptive_threshold": round(new_threshold, 4),
            "drift_flagged": self.adaptive.drift_flagged,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

        if verdict == "attaquant":
            result["explanation"] = self.explain(x_scaled)

        return result


def run_realtime_demo(n=50):
    ids = IntelligentIDS()
    df = generate_dataset(n_normal=n, n_attack_each=max(2, n // 8))
    df = df.sample(frac=1.0).reset_index(drop=True).head(n)

    for i, row in df.iterrows():
        res = ids.push_flow(row, ground_truth_known=True)
        tag = "[ALERTE]" if res["verdict"] == "attaquant" else "[OK]"
        expl = ""
        if "explanation" in res:
            top = ", ".join(f"{f}({v:+.3f})" for f, v in res["explanation"])
            expl = f" | causes: {top}"
        print(f"#{i:03d} {tag} verdict={res['verdict']:<10} err={res['ae_error']:<7} "
              f"score={res['ensemble_score']:<5} seuil_adapt={res['adaptive_threshold']:<7} "
              f"lat={res['latency_ms']}ms{expl}")


# ======================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "realtime"], default="train")
    args = parser.parse_args()
    if args.mode == "train":
        train_all()
    else:
        run_realtime_demo()
