# THREATLENS — Système IDS Deep Learning (version complète)

Détection d'intrusion réseau temps réel : distingue trafic normal / attaquant,
classifie le type d'attaque, s'explique, et s'adapte dans le temps.

## 🚀 Démarrage rapide

**Tu veux juste voir le système tourner, maintenant, sans rien installer ?**
→ Ouvre `threatlens_platform.html` dans un navigateur. Tout tourne en JS pur
(entraînement inclus, ~1.5s au chargement). C'est la version recommandée pour
une démo ou pour comprendre le système de bout en bout.

**Tu veux le code Python complet (entraînement, modèles, appli desktop) ?**
→ Suis la section [Installation](#installation) ci-dessous.

## 📦 Contenu du projet

| Fichier | Description |
|---|---|
| `threatlens_platform.html` | **Dashboard complet, tourne dans le navigateur.** 2 onglets : (1) Monitoring live avec toggle données équilibrées/réalistes (imbalance NSL-KDD), scénario d'attaque, matrice de confusion ; (2) Upload d'un vrai CSV NSL-KDD → parsing, entraînement et évaluation honnête sur données réelles, entièrement côté navigateur. Thème noir pur. Aucune installation requise. |
| `ids_desktop_app.py` | Application desktop (Tkinter, thème noir pur) : monitoring live, rejeu de scénario, ré-entraînement depuis l'interface. |
| `data_generator.py` | Génère le trafic réseau synthétique (normal + 4 types d'attaque : dos, probe, brute_force, r2u). |
| `preprocessing.py` | Normalisation des features, encodage des labels, split train/test. |
| `models.py` | Autoencoder (MLPRegressor) + classifieur (MLPClassifier) — scikit-learn. |
| `train.py` | Pipeline d'entraînement scikit-learn complet (fonctionne sans TensorFlow). |
| `realtime_simulation.py` | Simule un flux temps réel en console, avec verdicts colorés. |
| `scenario_capture.py` | Rejoue un scénario d'attaque réaliste (rafales DoS/probe/brute-force/r2u) et log le tout en JSON. |
| `deep_ids_tensorflow.py` | Version TensorFlow/Keras : deep autoencoder + LSTM séquentiel. *(nécessite `pip install tensorflow`, non exécutable dans cet environnement sans accès réseau)* |
| `intelligent_ids.py` | Version la plus avancée : CNN+LSTM+**Attention**, seuil adaptatif par EMA, décision **ensemble**, explicabilité par perturbation. *(nécessite TensorFlow)* |
| `real_data_loader.py` | Charge un vrai fichier NSL-KDD (KDDTrain+.txt) une fois téléchargé/uploadé, entraîne et évalue honnêtement le pipeline scikit-learn dessus (41 features réelles, one-hot, mapping des 38 attaques → 4 catégories). |
| `train_realistic.py` | Entraîne sur une répartition de classes calquée sur les vraies proportions NSL-KDD (très déséquilibrée) plutôt que le jeu synthétique équilibré — montre l'écart honnête de performance sur les classes rares. |
| `test_pipeline.py` | Suite de 11 tests (sans dépendance externe) validant les invariants du pipeline : formes de données, plages de valeurs, l'autoencoder détecte mieux les attaques que le normal, le classifieur bat le hasard, etc. `python3 test_pipeline.py`. |
| `tests/test_platform.js` | Suite de 22 tests automatisés (Playwright) pour `threatlens_platform.html` : chargement sans erreur JS, scénario d'attaque en direct → registre d'IDs/ports, export CSV, robustesse sur fichiers corrompus/vides/mal formés (upload NSL-KDD), entraînement de bout en bout sur données réelles, et couverture complète du mapping service→port face à la liste officielle NSL-KDD. Voir [tests/README.md](tests/README.md). |
| `adversarial_robustness_test.py` | 3 scénarios d'évasion : (1) camouflage statistique uniforme 0→90% (recall 1.00→0.63), (2) **mimétisme sélectif** — l'attaquant ne masque que les features surveillées (F1 s'effondre à 0.07, bien pire que le camouflage uniforme), (3) **poisoning du seuil adaptatif** par dérive lente (le seuil peut être gonflé de ~50% par un attaquant patient). |
| `capture_log.json` | Exemple de log JSON généré par `scenario_capture.py`. |
| `artifacts_*.pkl/json` | Modèles scikit-learn déjà entraînés (générés par `train.py`), réutilisables directement. |

## 🧠 Comment le système décide

```
flux réseau → normalisation → Autoencoder (score d'anomalie)
                                      │
                          suspect ?  ─┼─ non → NORMAL
                                      │
                                     oui
                                      ▼
                          Classifieur → type d'attaque probable
                                      │
                          Décision ensemble = f(score anomalie, confiance classifieur)
                                      │
                                      ▼
                         NORMAL / SUSPECT / ATTAQUANT (+ explication si alerte)
```

Le seuil d'anomalie n'est pas figé : il se recalcule en continu par moyenne
mobile sur le trafic confirmé normal (s'adapte si les usages légitimes
évoluent, sans réentraînement complet).

## ⚙️ Installation

```bash
# Version scikit-learn (fonctionne partout, recommandée pour commencer)
pip install scikit-learn pandas numpy joblib matplotlib
python3 train.py                 # entraîne et sauvegarde les modèles (~30s)
python3 realtime_simulation.py   # simulation console
python3 scenario_capture.py      # scénario d'attaque avec log JSON
python3 ids_desktop_app.py       # application desktop (thème noir)
# Linux, si tkinter manquant : sudo apt install python3-tk

# Version TensorFlow (architectures avancées : LSTM, Attention)
pip install tensorflow
python3 deep_ids_tensorflow.py --mode train
python3 intelligent_ids.py --mode train
```

## 📊 Performance (sur données synthétiques — voir limites ci-dessous)

| Modèle | Résultat mesuré |
|---|---|
| Autoencoder (scikit-learn) | AUC 0.998, Precision 0.93, Recall 0.99 |
| Classifieur (scikit-learn) | Accuracy ~99% sur les 5 classes |
| Plateforme JS (avec camouflage d'attaques à 65%) | Precision ~1.00, Recall ~0.93, F1 ~0.96 |
| Robustesse adversariale (0%→90% camouflage progressif) | Recall 1.00 → 0.63 — dégradation mesurée, pas un chiffre unique |

## ⚠️ Limites — à lire avant tout usage réel

1. **Données 100% synthétiques.** Générées par des lois statistiques
   (gaussiennes, exponentielles, bêta) calibrées à la main — pas de vraies
   attaques, pas de vrai trafic. Les scores ci-dessus sont optimistes par
   construction, même avec le camouflage ajouté. Pour un usage réel, remplace
   `data_generator.py` par un vrai dataset (NSL-KDD, CICIDS2017/2018,
   UNSW-NB15) ou une vraie capture (Zeek, Suricata, NetFlow, Scapy).
2. **Pas de pipeline de production** : pas d'ingestion streaming (Kafka), pas
   d'intégration firewall/SIEM, pas de action automatique — le système
   alerte, il n'agit pas.
3. **Robustesse adversariale testée sur 3 vecteurs — vulnérabilités trouvées ET mitigées.**
   `adversarial_robustness_test.py` : camouflage uniforme (recall 1.00→0.63
   à 90%), **mimétisme sélectif** (un attaquant qui cible les bonnes features
   fait chuter le F1 à 0.07), et **poisoning du seuil adaptatif**. Pour ce
   dernier, la mitigation (plafond dur + alerte de dérive) est **implémentée
   dans le code**, pas juste recommandée : `AdaptiveThreshold` (Python,
   `intelligent_ids.py`) et son équivalent JS (`threatlens_platform.html`)
   plafonnent le seuil à 1.3x l'initial et lèvent un flag `drift_flagged`
   pour revue humaine — testé : sans plafond le seuil dérive à x1.78,
   avec plafond il est bloqué à x1.30.
4. **Ce projet est un POC pédagogique**, pas un produit de sécurité prêt à
   déployer.

## 🔒 Éthique / cadre légal

Outil **défensif** : protège un réseau en repérant du trafic malveillant, ne
sert pas à attaquer. Analyser du trafic réseau nécessite une autorisation
(consentement, politique d'entreprise, cadre légal local).
