# modele/mesurer_interface.py
# Mesure, sur le jeu de VALIDATION, ce qu'on perd en ne posant que les questions de l'interface simplifiée.
# Ne réentraîne rien et n'écrit rien : il relit les modèles sérialisés.
# Usage depuis la racine :  python modele/mesurer_interface.py

import sys
from pathlib import Path

import mlflow.sklearn
import numpy
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configuration import (
    CHEMIN_DONNEES_PAR_DEFAUT, CHEMIN_MODELE_VOLET1, COLONNE_SCORE_EPUISEMENT, COLONNES_VOLET1,
    MOTS_PAR_VARIABLE, VALEURS_PAR_DEFAUT, VARIABLES_INTERFACE, convertir_score_en_niveau,
)
from modele.entrainer_modeles import charger_donnees, separer_60_20_20

tableau = charger_donnees(CHEMIN_DONNEES_PAR_DEFAUT)
niveaux = tableau[COLONNE_SCORE_EPUISEMENT].apply(convertir_score_en_niveau)
_, variables_validation, _, _, niveaux_validation, _ = separer_60_20_20(tableau[COLONNES_VOLET1], niveaux)
modele = mlflow.sklearn.load_model(str(CHEMIN_MODELE_VOLET1))


def f1_macro(variables) -> float:
    return round(f1_score(niveaux_validation, modele.predict(variables), average="macro"), 3)


print("26 variables, valeurs exactes          :", f1_macro(variables_validation))

seulement_affichees = variables_validation.copy()
for colonne in COLONNES_VOLET1:
    if colonne not in VARIABLES_INTERFACE:
        seulement_affichees[colonne] = VALEURS_PAR_DEFAUT[colonne]
print("9 variables affichées, valeurs exactes :", f1_macro(seulement_affichees))

en_mots = seulement_affichees.copy()
for variable in VARIABLES_INTERFACE:
    mots = MOTS_PAR_VARIABLE[variable]
    if isinstance(mots[0][1], str):
        continue   # variable déjà en catégories : rien à arrondir
    valeurs_des_mots = numpy.array([valeur for _, valeur in mots], dtype=float)
    en_mots[variable] = [valeurs_des_mots[numpy.abs(valeurs_des_mots - valeur).argmin()]
                         for valeur in variables_validation[variable]]
print("9 variables affichées, réponses en mots :", f1_macro(en_mots))
