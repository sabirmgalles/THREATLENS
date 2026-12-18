"""
real_data_loader.py
=====================
Charge le VRAI dataset NSL-KDD (41 features officielles) une fois que tu
l'as uploadé, et entraîne le même pipeline (autoencoder + classifieur)
dessus — pour comparer honnêtement aux résultats obtenus sur données
synthétiques.

Où trouver le fichier (à télécharger toi-même, puis à uploader ici) :
  - Kaggle: https://www.kaggle.com/datasets/hassan06/nslkdd
  - Hugging Face: https://huggingface.co/datasets/Mireu-Lab/NSL-KDD
  - GitHub (KDDTrain+.txt / KDDTrain+_20Percent.txt) : plusieurs mirroirs,
    voir jmnwong/NSL-KDD-Dataset ou defcom17/NSL_KDD

Usage :
    python3 real_data_loader.py /mnt/user-data/uploads/KDDTrain+.txt
    python3 real_data_loader.py /mnt/user-data/uploads/KDDTrain+.txt --test /mnt/user-data/uploads/KDDTest+.txt
"""

import argparse
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_fscore_support,
)

from models import build_autoencoder, train_autoencoder, reconstruction_error, compute_threshold, build_classifier

# ---------------------------------------------------------------------------
# Schéma officiel NSL-KDD (41 colonnes + label + difficulty)
# ---------------------------------------------------------------------------
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in COLUMNS if c not in CATEGORICAL + ["label", "difficulty"]]

# Mapping des ~38 attaques précises vers les 4 grandes catégories NSL-KDD standard
ATTACK_CATEGORY = {
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos", "smurf": "dos",
    "teardrop": "dos", "mailbomb": "dos", "processtable": "dos", "udpstorm": "dos",
    "apache2": "dos", "worm": "dos",
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe", "satan": "probe",
    "mscan": "probe", "saint": "probe",
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l", "multihop": "r2l",
    "phf": "r2l", "spy": "r2l", "warezclient": "r2l", "warezmaster": "r2l",
    "xlock": "r2l", "xsnoop": "r2l", "snmpguess": "r2l", "snmpgetattack": "r2l",
    "httptunnel": "r2l", "sendmail": "r2l", "named": "r2l",
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r", "rootkit": "u2r",
    "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}


def load_nsl_kdd(path):
    """Charge un fichier KDDTrain+.txt / KDDTest+.txt (pas d'en-tête, virgules)."""
    df = pd.read_csv(path, names=COLUMNS, header=None)
    df["label"] = df["label"].str.strip()
    df["category"] = df["label"].apply(
        lambda x: "normal" if x == "normal" else ATTACK_CATEGORY.get(x, "autre")
    )
    unknown = df[df["category"] == "autre"]["label"].unique()
    if len(unknown):
        print(f"⚠ Labels non reconnus (ignorés dans le mapping): {list(unknown)}")
    return df


def build_pipeline(df_train):
    ct = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    X = ct.fit_transform(df_train)
    if hasattr(X, "toarray"):
        X = X.toarray()
    return ct, X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train_path", help="Chemin vers KDDTrain+.txt (ou .csv)")
    parser.add_argument("--test", dest="test_path", default=None,
                         help="Chemin vers KDDTest+.txt (optionnel, sinon split auto)")
    args = parser.parse_args()

    print(f"=== Chargement de {args.train_path} ===")
    df = load_nsl_kdd(args.train_path)
    print(df["category"].value_counts())
    print(f"\nTotal: {len(df)} enregistrements réels NSL-KDD\n")

    if args.test_path:
        df_test = load_nsl_kdd(args.test_path)
        df_full_for_fit = df  # scaler/encoder fit sur train seulement (correct)
    else:
        df, df_test = train_test_split(df, test_size=0.25, random_state=42, stratify=df["category"])
        df_full_for_fit = df

    print("=== Préprocessing (41 features réelles, one-hot sur protocol/service/flag) ===")
    ct, X_train = build_pipeline(df_full_for_fit)
    X_test = ct.transform(df_test)
    if hasattr(X_test, "toarray"):
        X_test = X_test.toarray()

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(df["category"])
    # Le test peut contenir des catégories vues seulement au test (u2r rare) -> filtrer si besoin
    mask = df_test["category"].isin(label_encoder.classes_)
    df_test = df_test[mask]
    X_test = X_test[mask.values]
    y_test = label_encoder.transform(df_test["category"])
    y_train_binary = (df["category"] != "normal").astype(int).values
    y_test_binary = (df_test["category"] != "normal").astype(int).values

    print(f"Dimension des features après encodage: {X_train.shape[1]}\n")

    print("=== Autoencoder (entraîné sur trafic normal réel uniquement) ===")
    X_train_normal = X_train[y_train_binary == 0]
    ae = build_autoencoder(input_dim=X_train.shape[1])
    train_autoencoder(ae, X_train_normal)

    err_train_normal = reconstruction_error(ae, X_train_normal)
    threshold = compute_threshold(err_train_normal, percentile=95.0)
    err_test = reconstruction_error(ae, X_test)
    ae_pred = (err_test > threshold).astype(int)

    auc = roc_auc_score(y_test_binary, err_test)
    p, r, f1, _ = precision_recall_fscore_support(y_test_binary, ae_pred, average="binary")
    print(f"Seuil (p95): {threshold:.4f} | AUC: {auc:.3f} | Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f}")
    print("Matrice de confusion (0=normal, 1=attaque):")
    print(confusion_matrix(y_test_binary, ae_pred))

    print("\n=== Classifieur (catégorie d'attaque, sur données réelles) ===")
    clf = build_classifier()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

    print("=== Sauvegarde (préfixe 'real_') ===")
    joblib.dump(ae, "real_autoencoder.pkl")
    joblib.dump(clf, "real_classifier.pkl")
    joblib.dump(ct, "real_column_transformer.pkl")
    joblib.dump(label_encoder, "real_label_encoder.pkl")
    with open("real_threshold.json", "w") as f:
        json.dump({"threshold": float(threshold)}, f, indent=2)
    print("OK -> real_autoencoder.pkl, real_classifier.pkl, real_column_transformer.pkl")
    print("\n⚠ Ces résultats sont sur données RÉELLES — attends-toi à des scores plus bas et")
    print("  plus honnêtes que sur les données synthétiques (surtout pour u2r/r2l, très rares).")


if __name__ == "__main__":
    main()
