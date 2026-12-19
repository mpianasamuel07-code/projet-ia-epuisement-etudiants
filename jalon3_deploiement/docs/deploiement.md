# Déploiement pour présenter en classe

Rien n'a été déployé. Ce document prépare la décision.

## Option A : Google Cloud Run (méthode du cours)

Vidéo de la professeure : https://www.youtube.com/watch?v=xaI03GSya0g (dépôt de référence : LeCoinStat/ProjetDeploiementModele).
Le `Dockerfile` lit déjà la variable `PORT` (Cloud Run la fixe à 8080). Commandes (à lancer par Olleisk, dans PowerShell, après `gcloud auth login`) :

```powershell
$PROJECT_ID="votre-projet"; $REGION="northamerica-northeast1"; $REPO_NAME="projetml"; $IMAGE_NAME="api-risque-epuisement"; $IMAGE_TAG="v1"
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create $REPO_NAME --repository-format=docker --location=$REGION
gcloud builds submit --tag "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO_NAME/${IMAGE_NAME}:$IMAGE_TAG" .
gcloud run deploy api-risque-epuisement --image "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO_NAME/${IMAGE_NAME}:$IMAGE_TAG" --platform managed --region $REGION --allow-unauthenticated --memory 1Gi
```

À faire soi-même : un projet Google Cloud avec facturation activée, `gcloud` installé et connecté, les trois services activés (commande ci-dessus). Adresse obtenue : `https://api-risque-epuisement-…run.app/interface`.
Points à vérifier : la mémoire (1 Gi demandé par prudence, à confirmer au premier lancement) ; le démarrage à froid charge les deux modèles et calcule le registre (150 étudiants), donc **ouvrir la page une fois avant le passage en classe**.

## Option B : Vercel

Mesures et documentation consultées le 13 décembre 2026 :
- **Taille** : les dépendances de `requirements.txt` pèsent **335 Mo** installées (scipy 81, pandas 42, scikit-learn 32, numpy 30 + bibliothèques natives), mesuré sous Python 3.13. La limite standard des fonctions Python de Vercel est de **500 Mo** non compressés (documentation : https://vercel.com/docs/functions/runtimes/python). Ça passe, avec ~165 Mo de marge. L'ancienne limite de 250 Mo aurait échoué.
- **Flask** : Vercel détecte Flask et sert l'application WSGI comme fonction (https://vercel.com/docs/frameworks/backend/flask). Il faudrait ajouter un point d'entrée adapté (`app` exportée) et probablement un `vercel.json` ; le chargement des modèles et du registre se fait à chaque démarrage à froid de la fonction.
- **Démarrage à froid** : non mesuré (je n'ai pas de compte Vercel). Avec 335 Mo de dépendances et deux modèles chargés, prévoir plusieurs secondes à la première requête.
- Vercel n'est pas la méthode du cours (Docker + Cloud Run).

## Comparaison en 6 lignes

| | A. Cloud Run | B. Vercel |
|---|---|---|
| Respect du cours | Oui (même méthode que la vidéo) | Non (hors cours, à justifier) |
| Docker | Utilisé tel quel | Non utilisé |
| Mise en place | Plus longue (facturation, 3 services) mais déjà décrite | Courte si ça passe, mais adaptation du code à prévoir |
| Risque en classe | Démarrage à froid à réchauffer | Démarrage à froid + taille proche de la limite |
| Coût | Quasi nul pour une démonstration, facturation à activer | Gratuit possible, limites du plan à vérifier |
| Recommandation | **Recommandé** | Seulement si Cloud Run est bloqué |

## Plan de secours si internet tombe

1. **Local avec Python** (le plus simple, sans Docker) : dans PowerShell, dossier du projet : `python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `python -m pip install -r requirements.txt`, `python main.py`, ouvrir http://127.0.0.1:8000/interface. Faire l'installation **avant** le jour J (elle demande internet).
2. **Local avec Docker** : `docker build -t api-risque-epuisement .` puis `docker run -p 8000:8000 api-risque-epuisement` (Docker Desktop doit être démarré).
3. Prévoir deux profils prêts à montrer : un étudiant au niveau « Aucun signe préoccupant » et un au niveau « Consultation urgente » (le registre contient les deux).
