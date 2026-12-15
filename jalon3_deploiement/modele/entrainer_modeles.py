# modele/entrainer_modeles.py
# Reproduit les pipelines du cahier de charges (Jalon 2) et les sérialise avec MLflow.
#   Volet 1 : niveau de risque d'épuisement (burnout_level, 3 classes), régression logistique
#   Volet 2 : propension à consulter (seeks_career_counseling), régression logistique pondérée
# Séparation 60 / 20 / 20 stratifiée (graine 42). Le jeu de TEST n'est pas utilisé ici.
#
# Lancer depuis la racine :  python modele/entrainer_modeles.py [chemin_du_csv]

import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configuration import (
    CATEGORIES_ORDINALES, CHEMIN_DONNEES_PAR_DEFAUT, CHEMIN_MODELE_VOLET1, CHEMIN_MODELE_VOLET2,
    COLONNE_CIBLE_SOUTIEN, COLONNE_SCORE_EPUISEMENT, COLONNES_NOMINALES, COLONNES_NUMERIQUES,
    COLONNES_ORDINALES, COLONNES_VOLET1, COLONNES_VOLET2, GRAINE_ALEATOIRE,
    SEUIL_DECISION_SOUTIEN, convertir_score_en_niveau,
)
from modele.serialisation_mlflow import sauvegarder_avec_mlflow


def charger_donnees(chemin_csv: Path) -> pd.DataFrame:
    if not chemin_csv.exists():
        raise FileNotFoundError(
            f"CSV introuvable : {chemin_csv}\n"
            "Copie le fichier Kaggle dans modele/data/donnees_etudiants.csv, ou lance "
            "python modele/generer_donnees_demo.py pour tester la chaîne."
        )
    tableau = pd.read_csv(chemin_csv)
    # Les cases vides de primary_ai_tools_used veulent dire « aucun outil »
    tableau["primary_ai_tools_used"] = tableau["primary_ai_tools_used"].fillna("Aucun")
    return tableau


def construire_pretraitement(colonnes_numeriques: list) -> ColumnTransformer:
    """Prétraitement DANS le pipeline : appris sur l'entraînement seulement (pas de fuite)."""
    traitement_numerique = Pipeline([
        ("imputation_mediane", SimpleImputer(strategy="median")),
        ("mise_a_echelle", StandardScaler()),
    ])
    traitement_ordinal = Pipeline([
        ("imputation_plus_frequent", SimpleImputer(strategy="most_frequent")),
        ("encodage_ordinal", OrdinalEncoder(
            categories=[CATEGORIES_ORDINALES[nom] for nom in COLONNES_ORDINALES],
            handle_unknown="use_encoded_value", unknown_value=-1)),
        ("mise_a_echelle", StandardScaler()),
    ])
    traitement_nominal = Pipeline([
        ("imputation_plus_frequent", SimpleImputer(strategy="most_frequent")),
        ("encodage_one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeriques", traitement_numerique, colonnes_numeriques),
        ("ordinales", traitement_ordinal, COLONNES_ORDINALES),
        ("nominales", traitement_nominal, COLONNES_NOMINALES),
    ])


def separer_60_20_20(variables, cible):
    """60 % entraînement, 20 % validation, 20 % test (stratifié, graine 42)."""
    (variables_entrainement, variables_reste,
     cible_entrainement, cible_reste) = train_test_split(
        variables, cible, test_size=0.40, stratify=cible, random_state=GRAINE_ALEATOIRE)
    (variables_validation, variables_test,
     cible_validation, cible_test) = train_test_split(
        variables_reste, cible_reste, test_size=0.50, stratify=cible_reste, random_state=GRAINE_ALEATOIRE)
    return (variables_entrainement, variables_validation, variables_test,
            cible_entrainement, cible_validation, cible_test)


def entrainer_volet1(tableau: pd.DataFrame) -> None:
    variables = tableau[COLONNES_VOLET1]
    niveaux = tableau[COLONNE_SCORE_EPUISEMENT].apply(convertir_score_en_niveau)
    (variables_entrainement, variables_validation, _,
     niveaux_entrainement, niveaux_validation, _) = separer_60_20_20(variables, niveaux)

    pipeline = Pipeline([
        ("pretraitement", construire_pretraitement(COLONNES_NUMERIQUES)),
        ("modele", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(variables_entrainement, niveaux_entrainement)
    predictions = pipeline.predict(variables_validation)

    metriques = {
        "validation_accuracy": accuracy_score(niveaux_validation, predictions),
        "validation_f1_macro": f1_score(niveaux_validation, predictions, average="macro"),
        "validation_rappel_eleve": recall_score(niveaux_validation, predictions, labels=[2], average="macro"),
    }
    identifiant_run = sauvegarder_avec_mlflow(
        pipeline=pipeline, nom_experience="Volet1_Epuisement",
        nom_modele_registre="volet1_risque_epuisement", dossier_sortie=CHEMIN_MODELE_VOLET1,
        exemple_entree=variables_validation.head(3), predictions_exemple=predictions[:3],
        parametres={"modele": "LogisticRegression", "max_iter": 1000,
                    "nombre_variables": len(COLONNES_VOLET1), "separation": "60/20/20", "graine": GRAINE_ALEATOIRE},
        metriques=metriques, nom_run="regression_logistique_volet1",
    )
    print("Volet 1 :", {nom: round(valeur, 3) for nom, valeur in metriques.items()}, "| run", identifiant_run)


def entrainer_volet2(tableau: pd.DataFrame) -> None:
    # Une cible vide ne peut ni entraîner ni évaluer un modèle : on retire ces lignes
    tableau_complet = tableau.dropna(subset=[COLONNE_CIBLE_SOUTIEN])
    variables = tableau_complet[COLONNES_VOLET2]
    cible = tableau_complet[COLONNE_CIBLE_SOUTIEN].astype(int)
    (variables_entrainement, variables_validation, _,
     cible_entrainement, cible_validation, _) = separer_60_20_20(variables, cible)

    pipeline = Pipeline([
        ("pretraitement", construire_pretraitement(COLONNES_NUMERIQUES + [COLONNE_SCORE_EPUISEMENT])),
        ("modele", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipeline.fit(variables_entrainement, cible_entrainement)
    probabilites_oui = pipeline.predict_proba(variables_validation)[:, 1]
    predictions = (probabilites_oui >= SEUIL_DECISION_SOUTIEN).astype(int)

    metriques = {
        "validation_f1_oui": f1_score(cible_validation, predictions),
        "validation_rappel_oui": recall_score(cible_validation, predictions),
        "validation_precision_oui": precision_score(cible_validation, predictions),
    }
    identifiant_run = sauvegarder_avec_mlflow(
        pipeline=pipeline, nom_experience="Volet2_Soutien",
        nom_modele_registre="volet2_soutien", dossier_sortie=CHEMIN_MODELE_VOLET2,
        exemple_entree=variables_validation.head(3), predictions_exemple=predictions[:3],
        parametres={"modele": "LogisticRegression", "max_iter": 1000, "class_weight": "balanced",
                    "seuil_decision": SEUIL_DECISION_SOUTIEN, "nombre_variables": len(COLONNES_VOLET2)},
        metriques=metriques, nom_run="regression_logistique_volet2",
    )
    print("Volet 2 :", {nom: round(valeur, 3) for nom, valeur in metriques.items()}, "| run", identifiant_run)


if __name__ == "__main__":
    chemin_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else CHEMIN_DONNEES_PAR_DEFAUT
    donnees_etudiants = charger_donnees(chemin_csv)
    entrainer_volet1(donnees_etudiants)
    entrainer_volet2(donnees_etudiants)
