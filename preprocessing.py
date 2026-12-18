"""
preprocessing.py
-----------------
Prépare les features pour les modèles: normalisation (StandardScaler),
encodage des labels, split train/test.
"""

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

from data_generator import FEATURES


def build_preprocessors(df):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES].values)

    label_encoder = LabelEncoder()
    y_multi = label_encoder.fit_transform(df["label"].values)
    y_binary = df["is_attack"].values

    return X, y_multi, y_binary, scaler, label_encoder


def split_data(X, y_multi, y_binary, test_size=0.25, random_state=42):
    (X_train, X_test,
     ym_train, ym_test,
     yb_train, yb_test) = train_test_split(
        X, y_multi, y_binary,
        test_size=test_size, random_state=random_state, stratify=y_multi
    )
    return X_train, X_test, ym_train, ym_test, yb_train, yb_test


def save_preprocessors(scaler, label_encoder, path_prefix="artifacts"):
    joblib.dump(scaler, f"{path_prefix}_scaler.pkl")
    joblib.dump(label_encoder, f"{path_prefix}_label_encoder.pkl")


def load_preprocessors(path_prefix="artifacts"):
    scaler = joblib.load(f"{path_prefix}_scaler.pkl")
    label_encoder = joblib.load(f"{path_prefix}_label_encoder.pkl")
    return scaler, label_encoder
