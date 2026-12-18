# Tests automatisés — `threatlens_platform.html`

22 tests de bout en bout (Playwright, Chromium headless) qui ouvrent le
dashboard dans un vrai navigateur — pas de simulation, pas de mock du DOM.

## Ce qui est couvert

1. **Chargement** — la page se charge, les modèles s'entraînent en arrière-plan
   dans le navigateur, aucune erreur JS.
2. **Scénario d'attaque en direct** — au moins une alerte est détectée, le
   registre d'IDs/ports se remplit correctement.
3. **Export CSV** — le fichier téléchargé a l'en-tête et le contenu attendus.
4. **Robustesse sur fichiers corrompus** (onglet "Données réelles") — fichier
   vide, texte aléatoire, valeurs numériques cassées, fichier trop petit :
   aucun cas ne doit faire planter la page, un message clair doit s'afficher.
5. **Upload NSL-KDD réel** — entraînement de bout en bout sur un vrai extrait
   de `KDDTrain+.txt`, métriques dans une plage plausible, registre de ports
   réels rempli, export CSV fonctionnel.
6. **Couverture du mapping service → port** — les 70 valeurs officielles de
   l'attribut `service` de NSL-KDD (cf. `KDDTrain+.arff`) doivent toutes avoir
   une entrée dans `SERVICE_PORT`.

## Lancer les tests

```bash
npm install                        # installe playwright (1ère fois)
npx playwright install chromium    # télécharge le navigateur si absent
npm test                           # = node tests/test_platform.js
```

Sort avec le code `0` si tout passe, `1` sinon — utilisable tel quel dans une
CI (GitHub Actions, GitLab CI, etc.).

## Note sur les CDN

`threatlens_platform.html` charge Chart.js depuis `cdnjs.cloudflare.com`.
Ces tests s'exécutent donc avec un accès internet normal, exactement comme un
utilisateur ouvrant la page. Aucune donnée n'est envoyée où que ce soit : le
CDN ne sert que la librairie de graphiques, tout le calcul (entraînement,
inférence) reste local au navigateur.
