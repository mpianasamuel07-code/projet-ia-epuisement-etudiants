# API de détection du risque d'épuisement chez les étudiants

Projet IA – Groupe 6 (Olleisk Doli, Samuel-William Mpiana). Phase de déploiement (UA3).
Deux modèles de régression logistique sont servis par une API Flask : le niveau de risque d'épuisement (volet 1) et la propension à consulter un conseiller (volet 2). Le résultat sert à orienter le soutien : **ce n'est pas un diagnostic**.

> **À savoir :** les modèles de `modeles_serialises/` ont été entraînés sur le jeu Kaggle **synthétique** de 15 000 étudiants (licence MIT), pas sur des données réelles. En relançant les modèles sauvegardés sur le jeu de validation (60 / 20 / 20, graine 42), on retrouve un F1 macro de 0,640 (volet 1) et un F1 « oui » de 0,597 (volet 2). Le résultat est une estimation, jamais un diagnostic. Modèles créés avec Python 3.15.0, scikit-learn 1.9.1 et MLflow 3.18.0 ; API testée avec Python 3.13.

## Voir l'interface

L'interface web est servie par l'API elle-même, dans le conteneur Docker. Pour la voir :

```text
docker build -t api-risque-epuisement .
docker run -p 8000:8000 api-risque-epuisement
```

Puis ouvrir **http://localhost:8000/** dans le navigateur.

| Adresse | Contenu |
|---|---|
| http://localhost:8000/ | Interface : dossier étudiant, évaluation en direct, niveau d'aide |
| http://localhost:8000/tableau-de-bord | Tableau de bord du personnel (150 étudiants) |
| http://localhost:8000/projet | Le projet : Jalons 1 et 2, modèle et résultats |
| http://localhost:8000/demonstration | Ancienne page de démonstration (formulaire complet) |

## Structure du projet

```text
.
├── main.py                    # API Flask : endpoints, validation Pydantic, journal des requêtes
├── configuration.py           # colonnes, valeurs permises, seuil, règle Faible / Moyen / Élevé
├── modeles_serialises/        # modèles sérialisés avec MLflow (copiés dans l'image Docker)
│   ├── volet1_risque_epuisement/
│   └── volet2_soutien/
├── modele/                    # tout ce qui sert à construire les modèles (exclu de l'image)
│   ├── entrainer_modeles.py        # pipelines des deux volets + sérialisation
│   ├── serialisation_mlflow.py     # fonction réutilisable (utilisable depuis le notebook)
│   ├── generer_donnees_demo.py     # faux CSV pour tester la chaîne
│   ├── data/                       # le CSV d'entraînement va ici (copie locale, non versionnée)
│   └── requirements.txt
├── test/
│   ├── test_api.py            # tests automatiques (pytest ou python)
│   ├── test_request.py        # appelle l'API locale ou déployée
│   ├── test.py                # recharge les modèles et prédit sans l'API
│   ├── client_streamlit.py    # client pour charger un CSV (base du tableau de bord)
│   ├── exemples.py            # deux étudiants d'exemple
│   └── requirements.txt
├── Dockerfile
├── .dockerignore
└── requirements.txt           # dépendances de l'API (versions fixées)
```

## 1. Construire et sérialiser les modèles (MLflow)

```bash
pip install -r modele/requirements.txt
# Copier le CSV du jeu Kaggle synthétique (à la racine du dépôt) dans modele/data/donnees_etudiants.csv   (ou, pour tester : python modele/generer_donnees_demo.py)
python modele/entrainer_modeles.py
```

Le script reproduit les décisions du cahier de charges : séparation 60 / 20 / 20 stratifiée (graine 42), `primary_ai_tools_used` vide recodé en « Aucun », imputation médiane / plus fréquent, `OrdinalEncoder` pour `college_tier` et `uses_ai_for_assignments`, `OneHotEncoder` pour les nominales, `StandardScaler`, `LogisticRegression(max_iter=1000)`, pondération des classes et seuil 0,50 au volet 2. Le jeu de test n'est pas utilisé.

Pour chaque volet, `serialisation_mlflow.py` enregistre dans MLflow le run (paramètres, métriques, signature, exemple d'entrée) et le Model Registry, puis copie le modèle dans `modeles_serialises/`. Par défaut, le suivi est local (`mlflow.db`). Pour envoyer les runs sur DagsHub, définir `MLFLOW_TRACKING_URI` (et les identifiants DagsHub) avant de lancer le script.

Si vous avez déjà vos pipelines dans le notebook, sérialisez-les directement :

```python
from modele.serialisation_mlflow import sauvegarder_avec_mlflow
from configuration import CHEMIN_MODELE_VOLET1
sauvegarder_avec_mlflow(pipeline=pipeline, nom_experience="Volet1_Epuisement",
    nom_modele_registre="volet1_risque_epuisement", dossier_sortie=CHEMIN_MODELE_VOLET1,
    exemple_entree=variables_validation.head(3),
    predictions_exemple=pipeline.predict(variables_validation.head(3)),
    parametres={"modele": "LogisticRegression"}, metriques={"validation_f1_macro": 0.64})
```

Les colonnes du pipeline doivent porter les noms de `configuration.py`.

## 2. Lancer l'API en local

```bash
pip install -r requirements.txt
python main.py                     # http://127.0.0.1:8000   (DEBUG_FLASK=1 pour le mode debug, développement seulement)
```

| Endpoint | Méthode | Rôle |
|---|---|---|
| `/` | GET | Message d'accueil |
| `/sante` | GET | Vérifie que l'API tourne et que les deux modèles sont chargés |
| `/predire` | POST | **Volet 1** : les 26 variables de l'étudiant → `niveau_risque` (Faible, Moyen, Élevé) et probabilités |
| `/predire-soutien` | POST | **Volet 2** : les mêmes 26 variables + `burnout_score` → `consultera_un_conseiller` et probabilité (seuil 0,50) |

Exemple de réponse de `/predire` :

```json
{"resultats": {"burnout_level": 2, "niveau_risque": "Élevé",
               "probabilites": {"Faible": 0.0, "Moyen": 0.0015, "Élevé": 0.9985},
               "avertissement": "Estimation statistique pour orienter le soutien. Ce n'est pas un diagnostic."}}
```

Les valeurs sont validées avec Pydantic (bornes du dictionnaire de données, catégories permises). Seules `self_learning_hours_per_week`, `social_media_hrs_per_day`, `sleep_hours` et `primary_ai_tools_used` peuvent être omises (le pipeline les impute, comme à l'entraînement). Une donnée invalide retourne un code 400.

## 3. Tester

```bash
pip install -r test/requirements.txt
python -m pytest test -v              # tests automatiques (40 tests)
python test/test_request.py           # appelle l'API qui tourne (ou python test/test_request.py URL_DEPLOYEE)
python test/test.py                   # modèles sans l'API
streamlit run test/client_streamlit.py
```

## 4. Conteneurisation (Docker)

```bash
docker build -t api-risque-epuisement .
docker run -p 8000:8000 api-risque-epuisement      # http://127.0.0.1:8000
# si le modèle a été entraîné avec une autre version de Python :
docker build --build-arg VERSION_PYTHON=3.11 -t api-risque-epuisement .
```

L'image contient seulement `main.py`, `configuration.py` et `modeles_serialises/` (voir `.dockerignore`). Les journaux des requêtes sortent dans la console du conteneur (`docker logs`).

## 5. Déploiement sur Google Cloud Run (même approche que le dépôt de référence)

```bash
PROJECT_ID="votre-projet"; REGION="northamerica-northeast1"; REPO_NAME="projetml"; IMAGE_NAME="api-risque-epuisement"; IMAGE_TAG="v1"

gcloud builds submit --tag ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:${IMAGE_TAG} .
gcloud run deploy --image ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:${IMAGE_TAG} --platform managed --region ${REGION}
```

Il faut d'abord activer Cloud Run, Cloud Build et Artifact Registry, et créer le dépôt `${REPO_NAME}`. Cloud Run fournit la variable `PORT` : le `Dockerfile` la lit.

## Risques de déploiement et ce qui est en place

| Risque | Mesure |
|---|---|
| Versions différentes entre l'entraînement et la production (le `.pkl` ne se recharge pas) | Versions fixées dans `requirements.txt` ; version de Python réglable dans le `Dockerfile` |
| Fichier `.pkl` venant d'une source non fiable (il peut exécuter du code au chargement) | On ne charge que nos propres modèles, versionnés dans ce dépôt |
| Données invalides ou absurdes | Validation Pydantic, erreurs 400, catégories inconnues refusées |
| Fuite d'information dans les erreurs | Détail technique dans les journaux serveur, message générique au client |
| Debug de Flask en production, serveur de développement | Debug désactivé par défaut ; gunicorn dans l'image |
| Conteneur en root | Utilisateur non privilégié |
| Données personnelles | Aucun `student_id` reçu ; les réponses sont journalisées (à protéger, à purger) |
| Biais (équité : Tier 1 moins bien servi au volet 2, groupe « Non-binary » petit) | À surveiller avec les requêtes journalisées avant tout usage réel |
| Mauvaise interprétation (« diagnostic ») | Avertissement dans chaque réponse |
| Dérive du modèle dans le temps | Surveillance des requêtes journalisées, réentraînement à planifier |

## Points à régler avant le Jalon 3

- **Le volet 2 demande `burnout_score`**, comme dans le modèle de l'équipe. Pour un nouvel étudiant, ce score n'existe pas : en production, il faudrait le remplacer par le niveau prédit au volet 1 (test déjà prévu dans le journal, Jalon 2) et réentraîner le volet 2 en conséquence.
- Le CSV du jeu Kaggle synthétique (licence MIT) n'est pas publié dans le dépôt (voir `.gitignore`) : il faut le copier dans `modele/data/` pour réentraîner ou pour lancer `python modele/mesurer_interface.py`.
- `StandardScaler` est aussi appliqué aux deux variables ordinales ; à aligner avec le notebook si ce n'est pas le cas.
- La règle de type de soutien (psychologique, carrière, usage de l'IA) n'est pas encore définie : elle pourra devenir un endpoint ou rester dans le tableau de bord.


## Interface web (démonstration et personnel)

- `GET /interface` : **interface simplifiée** (recherche d'un étudiant par nom ou numéro, 9 questions en mots, niveau d'aide en direct). `GET /api/interface` décrit les questions et les niveaux d'aide.
- `GET /` : page de démonstration (formulaire d'un étudiant, niveau Faible / Moyen / Élevé, facteurs qui expliquent le résultat, objectifs et résultats des Jalons 1 et 2, limites).
- `GET /tableau-de-bord` : interface du personnel (liste filtrable des étudiants avec leur niveau de risque, fiche détaillée au clic).
- `GET /api` : message JSON d'accueil ; `GET /api/registre`, `GET /api/etudiants/<numero>` : données du tableau de bord.
- Le registre (`registre/registre_etudiants.json`) vient d'un échantillon du jeu de données ; les **noms sont fictifs** (le jeu n'en contient pas).
  Pour le régénérer avec le vrai CSV : `python modele/generer_registre.py`, puis reconstruire l'image Docker.
