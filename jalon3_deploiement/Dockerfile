# Image Python officielle légère (API testée avec Python 3.13 ; modèles créés avec Python 3.15.0).
# Pour changer de version : docker build --build-arg VERSION_PYTHON=<version> -t api-risque-epuisement . (seule la 3.13 a été testée)
ARG VERSION_PYTHON=3.13
FROM python:${VERSION_PYTHON}-slim

# Affichage immédiat des messages de log
ENV PYTHONUNBUFFERED=True
# Cloud Run définit PORT lui-même (8080). En local avec Docker, on utilise 8000 par défaut.
ENV PORT=8000

ENV APP_HOME=/app
WORKDIR $APP_HOME

# 1) Dépendances d'abord : Docker garde cette couche en cache si requirements.txt ne change pas
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 2) Code et modèles sérialisés (le reste est exclu par .dockerignore)
COPY . ./

# 3) Ne pas rouler en root dans le conteneur
RUN useradd --create-home utilisateur_api
USER utilisateur_api

# gunicorn = serveur de production (le serveur de Flask est seulement pour le développement).
# 1 worker et 8 threads : les deux modèles ne sont chargés qu'une fois en mémoire.
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 0 main:app
