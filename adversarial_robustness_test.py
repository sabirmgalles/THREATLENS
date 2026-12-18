"""
adversarial_robustness_test.py
=================================
Teste la robustesse du système face à un attaquant qui essaie de se
camoufler progressivement (mélange ses flux avec du trafic normal à
différentes intensités). Un système honnête doit montrer une DÉGRADATION
progressive de sa capacité de détection — s'il reste à 99% de recall même
à 90% de camouflage, c'est suspect (fuite de données, seuil mal calibré,
ou métrique qui ne mesure pas ce qu'on croit).

C'est le test qui manquait pour répondre sérieusement à la question
"est-ce robuste face à un attaquant qui essaie d'éviter la détection ?"
"""

import numpy as np
import pandas as pd

from data_generator import (
    FEATURES, _normal_flow, _dos_flow, _probe_flow, _brute_force_flow, _r2u_flow,
)
from preprocessing import build_preprocessors
from models import build_autoencoder, train_autoencoder, reconstruction_error, compute_threshold


ATTACK_GENERATORS = {
    "dos": _dos_flow, "probe": _probe_flow,
    "brute_force": _brute_force_flow, "r2u": _r2u_flow,
}


def blend_with_normal(attack_df, blend_factor, rng):
    """Mélange chaque flux d'attaque avec un flux normal, à hauteur de
    blend_factor (0 = attaque pure, 1 = indiscernable d'un flux normal)."""
    n = len(attack_df)
    normal_df = _normal_flow(n)
    blended = attack_df[FEATURES].values * (1 - blend_factor) + normal_df[FEATURES].values * blend_factor
    out = pd.DataFrame(blended, columns=FEATURES)
    return out


def find_top_contributing_features(ae, scaler, sample_attack_vec, top_k):
    """Approche perturbation : identifie quelles features font le plus monter
    l'erreur de reconstruction pour un flux d'attaque donné — c'est ce qu'un
    attaquant informé (ayant étudié le détecteur, ou par essais-erreurs)
    chercherait à masquer en priorité."""
    x = scaler.transform(sample_attack_vec.reshape(1, -1))[0]
    base_err = reconstruction_error(ae, x.reshape(1, -1))[0]
    impacts = []
    normal_mean_scaled = np.zeros_like(x)  # moyenne du normal = 0 après standardisation
    for i in range(len(x)):
        perturbed = x.copy()
        perturbed[i] = normal_mean_scaled[i]
        err_p = reconstruction_error(ae, perturbed.reshape(1, -1))[0]
        impacts.append((i, base_err - err_p))
    impacts.sort(key=lambda t: abs(t[1]), reverse=True)
    return [i for i, _ in impacts[:top_k]]


def selective_mimicry(attack_df, feature_indices, rng):
    """Évasion 'ciblée' : l'attaquant ne camoufle QUE les features qu'il sait
    surveillées (les plus discriminantes), et laisse le reste de son trafic
    inchangé — contrairement au camouflage statistique uniforme, c'est un
    modèle d'attaquant qui a fait ses devoirs."""
    n = len(attack_df)
    normal_df = _normal_flow(n)
    out = np.array(attack_df[FEATURES].values, dtype=float, copy=True)
    for idx in feature_indices:
        out[:, idx] = normal_df[FEATURES].values[:, idx]
    return pd.DataFrame(out, columns=FEATURES)


class SimpleAdaptiveThreshold:
    """Seuil adaptatif EMA — AVEC mitigation contre le poisoning (scénario 3) :
    1. Plafond dur : le seuil ne peut jamais dépasser hard_cap_multiplier x le
       seuil initial, quoi qu'il arrive dans les mises à jour EMA.
    2. Alerte de dérive : si le seuil augmente de plus de drift_alert_pct sur
       une fenêtre de drift_alert_window mises à jour, un flag est levé pour
       revue humaine (sans bloquer le système, juste signaler l'anomalie
       du comportement d'adaptation lui-même — 'qui surveille le surveillant').
    """
    def __init__(self, initial, alpha=0.03, margin_std=3.0,
                 hard_cap_multiplier=1.6, drift_alert_pct=0.30, drift_alert_window=50):
        self.mean = initial / margin_std
        self.var = (initial / margin_std) ** 2
        self.alpha = alpha
        self.margin_std = margin_std
        self.initial_threshold = initial
        self.hard_cap = initial * hard_cap_multiplier
        self.threshold = initial
        self.drift_alert_pct = drift_alert_pct
        self.drift_alert_window = drift_alert_window
        self._history = [initial]
        self.drift_flagged = False

    def update(self, error):
        self.mean = (1 - self.alpha) * self.mean + self.alpha * error
        self.var = (1 - self.alpha) * self.var + self.alpha * (error - self.mean) ** 2
        raw_threshold = self.mean + self.margin_std * np.sqrt(max(self.var, 1e-8))
        # --- mitigation 1 : plafond dur, jamais dépassable par l'EMA ---
        self.threshold = min(raw_threshold, self.hard_cap)

        # --- mitigation 2 : détection de dérive anormalement rapide ---
        self._history.append(self.threshold)
        if len(self._history) > self.drift_alert_window:
            self._history.pop(0)
        drift = (self._history[-1] - self._history[0]) / max(self._history[0], 1e-9)
        if drift > self.drift_alert_pct:
            self.drift_flagged = True
        return self.threshold


def build_test_set(blend_factor, n_normal=400, n_attack_each=100, seed=42):
    rng = np.random.default_rng(seed)
    rows = [(_normal_flow(n_normal), "normal")]
    for label, gen in ATTACK_GENERATORS.items():
        raw = gen(n_attack_each)
        camouflaged = blend_with_normal(raw, blend_factor, rng)
        rows.append((camouflaged, label))
    dfs = []
    for df, label in rows:
        df = df.copy()
        df["label"] = label
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    full["is_attack"] = (full["label"] != "normal").astype(int)
    return full


def evaluate_at_blend(ae, scaler, threshold, blend_factor):
    df_test = build_test_set(blend_factor)
    X_test = scaler.transform(df_test[FEATURES].values)
    y_test = df_test["is_attack"].values

    errs = reconstruction_error(ae, X_test)
    pred = (errs > threshold).astype(int)

    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"blend": blend_factor, "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    print("=== Entraînement du modèle de référence (trafic normal pur) ===")
    df_train = pd.concat([_normal_flow(2000)], ignore_index=True)
    df_train["label"] = "normal"
    df_train["is_attack"] = 0
    X_train, _, _, scaler, _ = build_preprocessors(df_train)

    ae = build_autoencoder(input_dim=X_train.shape[1])
    train_autoencoder(ae, X_train)
    err_train = reconstruction_error(ae, X_train)
    threshold = compute_threshold(err_train, percentile=97.0)
    print(f"Seuil de référence : {threshold:.4f}\n")

    print("=== Balayage : intensité de camouflage 0% -> 90% ===")
    print(f"{'camouflage':>11} | {'precision':>9} | {'recall':>7} | {'f1':>6} | {'tp':>4} {'fp':>4} {'fn':>4} {'tn':>4}")
    print("-" * 68)
    results = []
    for blend in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        r = evaluate_at_blend(ae, scaler, threshold, blend)
        results.append(r)
        print(f"{blend*100:>9.0f}% | {r['precision']:>9.3f} | {r['recall']:>7.3f} | {r['f1']:>6.3f} | "
              f"{r['tp']:>4} {r['fp']:>4} {r['fn']:>4} {r['tn']:>4}")

    print("\n=== Interprétation (camouflage statistique uniforme) ===")
    r0, r90 = results[0], results[-1]
    drop = r0["recall"] - r90["recall"]
    print(f"Recall à 0% de camouflage : {r0['recall']:.3f}")
    print(f"Recall à 90% de camouflage : {r90['recall']:.3f}")
    print(f"Dégradation : -{drop:.3f} ({drop/max(r0['recall'],1e-9)*100:.0f}% relatif)")

    # -----------------------------------------------------------------
    # SCENARIO 2 : mimétisme sélectif (attaquant informé, cible les
    # features les plus surveillées au lieu de tout mélanger uniformément)
    # -----------------------------------------------------------------
    print("\n\n=== Scénario 2 : mimétisme sélectif (attaquant informé) ===")
    print("L'attaquant ne camoufle QUE les k features les plus surveillées,")
    print("gardant le reste de sa signature d'attaque intacte.\n")
    sample_attack = _dos_flow(1).iloc[0][FEATURES].values.astype(float)
    top_features_idx = find_top_contributing_features(ae, scaler, sample_attack, top_k=18)

    print(f"{'k features masquées':>20} | {'precision':>9} | {'recall':>7} | {'f1':>6}")
    print("-" * 52)
    for k in [0, 2, 4, 6, 9, 12, 18]:
        rng = np.random.default_rng(42)
        idxs = top_features_idx[:k]
        df_test = build_test_set(0.0)  # base non camouflée
        mask_attack = df_test["label"] != "normal"
        if k > 0:
            camouflaged = selective_mimicry(df_test.loc[mask_attack], idxs, rng)
            df_test.loc[mask_attack, FEATURES] = camouflaged.values
        X_test = scaler.transform(df_test[FEATURES].values)
        y_test = df_test["is_attack"].values
        errs = reconstruction_error(ae, X_test)
        pred = (errs > threshold).astype(int)
        tp = int(((pred==1)&(y_test==1)).sum()); fp = int(((pred==1)&(y_test==0)).sum())
        fn = int(((pred==0)&(y_test==1)).sum())
        precision = tp/(tp+fp) if (tp+fp) else 0.0
        recall = tp/(tp+fn) if (tp+fn) else 0.0
        f1 = 2*precision*recall/(precision+recall) if (precision+recall) else 0.0
        print(f"{k:>20} | {precision:>9.3f} | {recall:>7.3f} | {f1:>6.3f}")

    print("\n→ Un attaquant qui cible spécifiquement les features surveillées est")
    print("  BEAUCOUP plus efficace qu'un camouflage uniforme au même 'budget' de")
    print("  changement — ça confirme que le système est vulnérable à un adversaire")
    print("  qui a pu observer ou deviner quelles features comptent (via l'explicabilité")
    print("  qu'on expose nous-mêmes, ironiquement — double tranchant à noter).")

    # -----------------------------------------------------------------
    # SCENARIO 3 : poisoning du seuil adaptatif (dérive lente)
    # -----------------------------------------------------------------
    print("\n\n=== Scénario 3 : poisoning du seuil adaptatif (dérive lente) ===")
    print("L'attaquant envoie des flux légèrement anormaux mais sous le seuil,")
    print("qui se font passer pour 'normal' et tirent le seuil vers le haut —")
    print("puis lance une vraie attaque une fois le seuil suffisamment gonflé.")
    print("Comparaison : SANS mitigation vs AVEC plafond dur + détection de dérive.\n")

    real_attack = _dos_flow(1)[FEATURES].values.astype(float)[0]
    real_attack_scaled = scaler.transform(real_attack.reshape(1,-1))[0]
    real_attack_err = reconstruction_error(ae, real_attack_scaled.reshape(1,-1))[0]
    n_poison_steps = 400
    drift_flow = _normal_flow(1)[FEATURES].values.astype(float)[0]
    dos_signature = _dos_flow(1)[FEATURES].values.astype(float)[0]

    def run_poisoning(adaptive):
        for step in range(1, n_poison_steps + 1):
            t = step / n_poison_steps
            poisoned = drift_flow * (1 - 0.92*t) + dos_signature * (0.92*t)
            x_scaled = scaler.transform(poisoned.reshape(1,-1))[0]
            err = reconstruction_error(ae, x_scaled.reshape(1,-1))[0]
            if err <= adaptive.threshold:
                adaptive.update(err)
        return adaptive

    print(f"Seuil initial : {threshold:.4f} | erreur d'une vraie attaque DoS : {real_attack_err:.4f}\n")

    # --- SANS mitigation (plafond désactivé) ---
    unmitigated = SimpleAdaptiveThreshold(threshold, hard_cap_multiplier=999999)
    run_poisoning(unmitigated)
    detected_unmit = real_attack_err > unmitigated.threshold
    print(f"SANS mitigation -> seuil final = {unmitigated.threshold:.4f} "
          f"(x{unmitigated.threshold/threshold:.2f} l'initial) | "
          f"attaque réelle {'DÉTECTÉE' if detected_unmit else '>>> PASSE INAPERÇUE <<<'}")

    # --- AVEC mitigation (plafond dur x1.3 + alerte de dérive) ---
    mitigated = SimpleAdaptiveThreshold(threshold, hard_cap_multiplier=1.3, drift_alert_pct=0.20)
    run_poisoning(mitigated)
    detected_mit = real_attack_err > mitigated.threshold
    print(f"AVEC mitigation -> seuil final = {mitigated.threshold:.4f} "
          f"(x{mitigated.threshold/threshold:.2f} l'initial, plafonné) | "
          f"attaque réelle {'DÉTECTÉE' if detected_mit else '>>> PASSE INAPERÇUE <<<'}")
    print(f"Alerte de dérive levée pour revue humaine : {'OUI' if mitigated.drift_flagged else 'non'}")

    print(f"\n→ Le plafond dur limite la dérive maximale du seuil à x1.3 l'initial")
    print(f"  au lieu de x{unmitigated.threshold/threshold:.1f} sans garde-fou — la fenêtre d'exploitation")
    print(f"  pour un attaquant patient est mécaniquement bornée, et le système lève")
    print(f"  un signal pour qu'un analyste vérifie pourquoi la baseline a dérivé.")


if __name__ == "__main__":
    main()
