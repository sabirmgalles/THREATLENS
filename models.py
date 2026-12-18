"""
models.py
---------
Deux modèles complémentaires (approche hybride, standard en IDS):

1. Autoencoder (MLPRegressor, entraîné UNIQUEMENT sur trafic normal)
   -> détecte les anomalies via l'erreur de reconstruction.
   Avantage: détecte des attaques JAMAIS vues (zero-day-like),
   pas besoin de labels d'attaque pour l'entraîner.

2. Classifier (MLPClassifier, réseau de neurones multi-couches)
   -> une fois qu'un flux est jugé suspect, on prédit le TYPE d'attaque
   (dos / probe / brute_force / r2u) parmi les catégories connues.

Note: sklearn.neural_network utilise des perceptrons multi-couches (MLP),
c'est du deep learning "classique" (feedforward). Pour des architectures
plus avancées (LSTM/CNN sur séquences temporelles de paquets), il faut
TensorFlow/PyTorch (voir README pour le portage).
"""

import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier


def build_autoencoder(input_dim, bottleneck=4, random_state=42):
    # Architecture symétrique: input -> ... -> bottleneck -> ... -> output
    hidden = (input_dim, 12, bottleneck, 12, input_dim)
    ae = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=400,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=random_state,
    )
    return ae


def train_autoencoder(ae, X_normal_only):
    ae.fit(X_normal_only, X_normal_only)
    return ae


def reconstruction_error(ae, X):
    X_hat = ae.predict(X)
    return np.mean((X - X_hat) ** 2, axis=1)


def compute_threshold(errors_normal, percentile=97.0):
    return float(np.percentile(errors_normal, percentile))


def build_classifier(random_state=42):
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=500,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=random_state,
    )
    return clf
