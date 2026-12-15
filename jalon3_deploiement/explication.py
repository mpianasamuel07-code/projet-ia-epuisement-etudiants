# explication.py
# Explique une prédiction du volet 1 : quelles variables poussent l'étudiant vers « Élevé » ou vers « Faible ».
# La régression logistique rend ça possible : contribution d'une variable = coefficient × valeur transformée.
# Le point de départ est « l'étudiant moyen » (les variables numériques sont centrées par le StandardScaler).

import math

import numpy

from configuration import COLONNES_NOMINALES, GROUPES_TYPE_SOUTIEN, LIBELLES_FRANCAIS

CODE_CLASSE_ELEVE = 2
NOMBRE_FACTEURS_AFFICHES = 5


def retrouver_variable_d_origine(nom_colonne_transformee: str) -> str:
    """'nominales__gender_Male' -> 'gender' ; 'numeriques__age' -> 'age'."""
    nom_sans_prefixe = nom_colonne_transformee.split("__", 1)[1]
    if nom_colonne_transformee.startswith("nominales__"):
        for colonne in sorted(COLONNES_NOMINALES, key=len, reverse=True):
            if nom_sans_prefixe.startswith(colonne + "_"):
                return colonne
    return nom_sans_prefixe


def calculer_contributions(pipeline_risque, tableau_entree) -> dict:
    """Contribution de chaque variable d'origine au score de la classe « Élevé » (positive = augmente le risque)."""
    pretraitement = pipeline_risque.named_steps["pretraitement"]
    classificateur = pipeline_risque.named_steps["modele"]

    matrice_transformee = pretraitement.transform(tableau_entree)
    if hasattr(matrice_transformee, "toarray"):
        matrice_transformee = matrice_transformee.toarray()
    valeurs_transformees = numpy.asarray(matrice_transformee)[0]

    position_classe_eleve = list(classificateur.classes_).index(CODE_CLASSE_ELEVE)
    contributions_par_colonne = classificateur.coef_[position_classe_eleve] * valeurs_transformees

    contributions = {}
    for nom_colonne, contribution in zip(pretraitement.get_feature_names_out(), contributions_par_colonne):
        variable = retrouver_variable_d_origine(nom_colonne)
        contributions[variable] = contributions.get(variable, 0.0) + float(contribution)
    return contributions


def valeur_lisible(valeur):
    if valeur is None or (isinstance(valeur, float) and math.isnan(valeur)):
        return "non fournie (valeur moyenne utilisée)"
    return valeur.item() if hasattr(valeur, "item") else valeur


def lister_facteurs_principaux(contributions: dict, tableau_entree) -> list:
    variables_triees = sorted(contributions, key=lambda variable: abs(contributions[variable]), reverse=True)
    facteurs = []
    for variable in variables_triees[:NOMBRE_FACTEURS_AFFICHES]:
        contribution = contributions[variable]
        facteurs.append({
            "variable": variable,
            "libelle": LIBELLES_FRANCAIS.get(variable, variable),
            "valeur": valeur_lisible(tableau_entree.iloc[0][variable]),
            "effet": "augmente le risque" if contribution > 0 else "diminue le risque",
            "poids": round(contribution, 2),
        })
    return facteurs


def suggerer_type_de_soutien(contributions: dict):
    """Règle provisoire du cahier de charges : le groupe de facteurs qui pèse le plus vers « Élevé »."""
    poids_par_groupe = {
        nom_groupe: sum(max(contributions.get(variable, 0.0), 0.0) for variable in variables)
        for nom_groupe, variables in GROUPES_TYPE_SOUTIEN.items()
    }
    groupe_dominant = max(poids_par_groupe, key=poids_par_groupe.get)
    if poids_par_groupe[groupe_dominant] <= 0:
        return None
    return {"type": groupe_dominant, "provisoire": True,
            "note": "Règle simple du cahier de charges (hypothèse à valider au Jalon 3)."}
