# test/test.py
# Teste les modèles sérialisés SANS l'API : on les recharge avec MLflow et on prédit sur le CSV.
# Usage depuis la racine :  python test/test.py

import sys
from pathlib import Path

import mlflow.sklearn
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configuration import (CHEMIN_DONNEES_PAR_DEFAUT, CHEMIN_MODELE_VOLET1, CHEMIN_MODELE_VOLET2,
                           COLONNES_VOLET1, COLONNES_VOLET2)

modele_risque = mlflow.sklearn.load_model(str(CHEMIN_MODELE_VOLET1))
modele_soutien = mlflow.sklearn.load_model(str(CHEMIN_MODELE_VOLET2))

donnees_etudiants = pd.read_csv(CHEMIN_DONNEES_PAR_DEFAUT)
donnees_etudiants["primary_ai_tools_used"] = donnees_etudiants["primary_ai_tools_used"].fillna("Aucun")

# On garde seulement les colonnes d'entrée (sans les cibles ni student_id)
print("Volet 1 :", modele_risque.predict(donnees_etudiants[COLONNES_VOLET1])[:20])
print("Volet 2 :", modele_soutien.predict(donnees_etudiants[COLONNES_VOLET2])[:20])
