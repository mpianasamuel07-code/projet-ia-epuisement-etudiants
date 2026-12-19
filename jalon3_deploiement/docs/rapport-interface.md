# Rapport : interface simplifiée

Branche `interface-simplifiee`. Seulement des faits vérifiés le 13 décembre 2026.

## Ce qui a changé
- **Nouvelle page `/interface`** (`pages/interface.html`) : recherche par nom ou numéro d'étudiant, 9 questions en mots réparties en deux étapes (« Vie », « Utilisation de l'IA »), puis le résultat. Chaque réponse recalcule le résultat après 300 ms, avec une flèche ▲▼ qui montre ce qui a bougé.
- **Niveaux d'aide** (`configuration.py`, `NIVEAUX_AIDE`) selon la probabilité « Élevé » du volet 1 : moins de 50 % « Aucun signe préoccupant » ; 50 % à moins de 75 % « À surveiller » ; 75 % à moins de 85 % « Consultation recommandée » ; 85 % et plus « Consultation urgente ». Chaque niveau a une icône, un titre et un texte d'action (jamais la couleur seule).
- **API** : `/predire`, `/api/registre` et `/api/etudiants/<numero>` renvoient `niveau_aide` ; la fiche renvoie aussi `variables` et `reponses_en_mots` ; nouvelle route `/api/interface`. Aucun modèle ni pipeline modifié.
- **README corrigé** (modèles entraînés sur le jeu Kaggle synthétique, nombre de tests, CSV).
- **Tests** : 40 (18 existants + 22 nouveaux dans `test/test_interface.py`), tous verts. `test/conftest.py` règle le plantage de `python -m pytest test -v`.
- **Mesure** : `modele/mesurer_interface.py` (relit les modèles, n'écrit rien).

## Ce qui a été mesuré
- Modèles sauvegardés sur le jeu de validation : F1 macro 0,640 (volet 1), F1 « oui » 0,597 (volet 2).
- Seules 3 variables comptent (stress, motivation, dépendance à l'IA).
- F1 macro avec les 9 variables de l'écran en mots : 0,633 (perte d'environ 0,007).
- Registre de 150 étudiants : 89 « Aucun signe », 15 « À surveiller », 17 « Consultation recommandée », 29 « Consultation urgente ». Les quatre niveaux sont donc montrables en classe.
- Page testée dans un navigateur sans écran (Chromium) : aucun message d'erreur dans la console ; pas de défilement horizontal sur écran de 390 px de large.

## Ce qui reste ouvert
1. **Volcan** : non fait. Il attend `design/reference-volcan.png` (le fichier n'existe pas encore).
2. **Docker** : l'erreur exacte n'a pas été vue. Relecture du `Dockerfile` et du `.dockerignore` : rien d'anormal (Python 3.13, `PORT`, gunicorn). Les dépendances s'installent sous Python 3.13. La cause est donc probablement hors du projet (Docker Desktop arrêté, WSL, port 8000 pris). Voir « Si Docker ne démarre pas » plus bas.
3. **Déploiement** : rien déployé. Voir `docs/deploiement.md` (recommandation : Cloud Run).
4. **Seuils** 50 / 75 / 85 % : proposition à valider (à faire confirmer par la professeure).
5. **Définition des niveaux** : Faible = 1 à 4 dans le code, alors que des notes parlaient de 1 à 3. À vérifier avec le notebook du Jalon 2.
6. **Volet 2** : l'interface simplifiée ne l'affiche plus. Il reste disponible sur `/` et par l'API.

## Lancer en local (3 commandes)
```powershell
python -m pip install -r requirements.txt
python main.py
# puis ouvrir http://127.0.0.1:8000/interface
```
(Créer d'abord un environnement : `python -m venv .venv` puis `.\.venv\Scripts\Activate.ps1`.)

## Si Docker ne démarre pas
Colle ici le message d'erreur exact de `docker build` ou `docker run`. Vérifications de base : Docker Desktop est lancé (baleine stable dans la barre des tâches) ; `docker version` affiche « Server » ; le port 8000 est libre (sinon : `docker run -p 8001:8000 api-risque-epuisement`).

## Procédure en classe
1. La veille : déployer sur Cloud Run (`docs/deploiement.md`), ouvrir l'adresse `/interface` une fois pour réchauffer.
2. Le jour J : ouvrir `/interface`, chercher un étudiant « Consultation urgente », montrer la vue, changer le stress de « Très élevé » à « Faible » et montrer la flèche ▼ et le changement de niveau ; puis un étudiant « Aucun signe préoccupant ».
3. Secours sans internet : lancement local (3 commandes ci-dessus), installé à l'avance.
4. À dire : c'est une estimation sur un jeu synthétique, pas un diagnostic.

## À valider par Olleisk
- Les seuils 50 / 75 / 85 %.
- Les 9 variables gardées et les mots des échelles.
- Cloud Run comme déploiement.
