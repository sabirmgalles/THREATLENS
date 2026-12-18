"""
test_pipeline.py
==================
Suite de tests pour valider le pipeline scikit-learn — pas juste "ça tourne",
mais des assertions sur les formes, les plages de valeurs et les invariants
attendus.

Fonctionne SANS dépendance externe (juste assert + runner maison) :
    python3 test_pipeline.py

Et reste compatible pytest si tu l'as installé :
    pip install pytest && pytest test_pipeline.py -v
"""

import numpy as np

from data_generator import generate_dataset, generate_dataset_realistic, FEATURES
from preprocessing import build_preprocessors, split_data
from models import (
    build_autoencoder, train_autoencoder, reconstruction_error,
    compute_threshold, build_classifier,
)


def approx(value, target, abs_tol=0.02):
    return abs(value - target) <= abs_tol


# --------------------------------------------------------------------------
# data_generator
# --------------------------------------------------------------------------
def test_generate_dataset_shape():
    df = generate_dataset(n_normal=200, n_attack_each=50)
    assert len(df) == 200 + 4 * 50
    assert set(FEATURES).issubset(df.columns)
    assert set(df["label"].unique()) == {"normal", "dos", "probe", "brute_force", "r2u"}


def test_generate_dataset_no_negative_values():
    """Les features de type 'bytes', 'rate', 'count' ne doivent jamais être négatives."""
    df = generate_dataset(n_normal=300, n_attack_each=60)
    always_nonneg = ["src_bytes", "dst_bytes", "packet_rate", "avg_packet_size",
                      "count", "srv_count", "dst_host_count", "dst_host_srv_count"]
    for col in always_nonneg:
        assert (df[col] >= 0).all(), f"{col} contient des valeurs négatives"


def test_generate_dataset_rates_bounded_0_1():
    df = generate_dataset(n_normal=300, n_attack_each=60)
    rate_cols = ["serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate", "syn_flag_ratio"]
    for col in rate_cols:
        assert df[col].between(0, 1).all(), f"{col} doit être dans [0,1]"


def test_realistic_distribution_is_imbalanced():
    """Le mode réaliste doit produire une forte majorité de trafic normal,
    et des classes rares (r2u) nettement minoritaires — c'est tout l'intérêt
    de cette fonction par rapport à generate_dataset()."""
    df = generate_dataset_realistic(total_n=8000)
    counts = df["label"].value_counts(normalize=True)
    assert counts["normal"] > 0.45
    assert counts["r2u"] < 0.01
    assert counts["normal"] > counts["dos"] > counts["probe"] > counts["brute_force"] > counts["r2u"]


def test_is_attack_flag_consistent_with_label():
    df = generate_dataset(n_normal=100, n_attack_each=20)
    assert (df.loc[df["label"] == "normal", "is_attack"] == 0).all()
    assert (df.loc[df["label"] != "normal", "is_attack"] == 1).all()


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------
def test_build_preprocessors_standardizes():
    df = generate_dataset(n_normal=400, n_attack_each=100)
    X, y_multi, y_binary, scaler, label_encoder = build_preprocessors(df)
    assert X.shape == (len(df), len(FEATURES))
    # une standardisation correcte donne une moyenne ~0 et un écart-type ~1 par colonne
    assert np.allclose(X.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(X.std(axis=0), 1, atol=1e-6)


def test_split_data_preserves_row_count():
    df = generate_dataset(n_normal=300, n_attack_each=80)
    X, y_multi, y_binary, scaler, label_encoder = build_preprocessors(df)
    X_train, X_test, ym_train, ym_test, yb_train, yb_test = split_data(X, y_multi, y_binary, test_size=0.3)
    assert len(X_train) + len(X_test) == len(X)
    ratio = len(X_test) / len(X)
    assert 0.28 <= ratio <= 0.32


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def test_autoencoder_reconstructs_normal_better_than_attacks():
    """Propriété clé du système : l'erreur de reconstruction doit être
    statistiquement plus élevée pour les attaques que pour le trafic normal
    sur lequel l'autoencoder a été entraîné."""
    df = generate_dataset(n_normal=500, n_attack_each=150)
    X, y_multi, y_binary, scaler, label_encoder = build_preprocessors(df)
    X_train, X_test, ym_train, ym_test, yb_train, yb_test = split_data(X, y_multi, y_binary)

    ae = build_autoencoder(input_dim=X.shape[1])
    train_autoencoder(ae, X_train[yb_train == 0])

    err_normal = reconstruction_error(ae, X_test[yb_test == 0])
    err_attack = reconstruction_error(ae, X_test[yb_test == 1])
    assert err_attack.mean() > err_normal.mean(), (
        "Les attaques devraient avoir une erreur de reconstruction moyenne "
        "plus élevée que le trafic normal — sinon l'autoencoder n'apprend rien."
    )


def test_compute_threshold_is_a_high_percentile():
    errors = np.array([0.1, 0.2, 0.15, 0.3, 5.0, 0.12, 0.18])
    t = compute_threshold(errors, percentile=97.0)
    assert t <= errors.max()
    assert t >= np.percentile(errors, 90)


def test_classifier_predict_proba_sums_to_one():
    df = generate_dataset(n_normal=300, n_attack_each=80)
    X, y_multi, y_binary, scaler, label_encoder = build_preprocessors(df)
    X_train, X_test, ym_train, ym_test, yb_train, yb_test = split_data(X, y_multi, y_binary)

    clf = build_classifier()
    clf.fit(X_train, ym_train)
    proba = clf.predict_proba(X_test)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert proba.shape[1] == len(label_encoder.classes_)


def test_classifier_beats_random_baseline():
    """Le classifieur doit faire significativement mieux qu'un tirage aléatoire
    (20% de chances pour 5 classes) — sanity check anti-régression."""
    df = generate_dataset(n_normal=500, n_attack_each=150)
    X, y_multi, y_binary, scaler, label_encoder = build_preprocessors(df)
    X_train, X_test, ym_train, ym_test, yb_train, yb_test = split_data(X, y_multi, y_binary)

    clf = build_classifier()
    clf.fit(X_train, ym_train)
    acc = clf.score(X_test, ym_test)
    assert acc > 0.5, f"Accuracy {acc:.2f} trop proche du hasard (5 classes = 20% de base)"


if __name__ == "__main__":
    import sys
    import traceback

    tests = [(name, obj) for name, obj in list(globals().items())
             if name.startswith("test_") and callable(obj)]
    passed, failed = 0, 0
    print(f"Exécution de {len(tests)} tests...\n")
    for name, fn in tests:
        try:
            fn()
            print(f"  \033[38;5;80mPASS\033[0m  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  \033[38;5;203mFAIL\033[0m  {name} — {e}")
            failed += 1
        except Exception as e:
            print(f"  \033[38;5;203mERROR\033[0m {name} — {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passés, {failed} échoués sur {len(tests)}.")
    sys.exit(1 if failed else 0)
