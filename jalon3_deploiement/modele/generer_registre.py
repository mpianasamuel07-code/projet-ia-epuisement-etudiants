# modele/generer_registre.py
# Prépare le « registre » affiché dans le tableau de bord du personnel : un échantillon d'étudiants du jeu de données,
# avec un numéro d'étudiant et un nom.
# Le jeu de données Kaggle ne contient AUCUN nom : noms et numéros sont FICTIFS, générés (graine fixe) pour la démonstration.
# Le prénom respecte la colonne gender (Male, Female, Non-binary) ; le numéro d'étudiant est unique, à 7 chiffres.
# Usage (depuis la racine du projet) :  python modele/generer_registre.py
# Le fichier créé (registre/registre_etudiants.json) est copié dans l'image Docker ; le modèle calcule le risque au démarrage.

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configuration import CHEMIN_DONNEES_PAR_DEFAUT, CHEMIN_REGISTRE, COLONNES_VOLET1, GRAINE_ALEATOIRE

NOMBRE_ETUDIANTS = 150
PRENOMS_PAR_GENRE = {   # le prénom suit la colonne « gender » du jeu de données
    "Male": ["Alexandre", "Ibrahim", "Kevin", "Nicolas", "Samuel", "Yanis", "Olivier", "Gabriel", "Daniel", "Arjun",
             "Thomas", "Raphaël", "Jonathan", "Maxime", "Karim", "Jérémie", "Étienne", "David", "Cédric", "Mohamed"],
    "Female": ["Aïcha", "Amélie", "Camille", "Sarah", "Fatou", "Léa", "Chloé", "Inès", "Mariam", "Julie",
               "Priya", "Emma", "Nadia", "Sophie", "Aminata", "Laurence", "Anaïs", "Rania", "Mélissa", "Zoé"],
    "Non-binary": ["Alex", "Dominique", "Camille", "Charlie", "Sasha", "Morgan", "Jules", "Robin", "Andréa", "Noa"],
}
NOMS = ["Aïcha", "Alexandre", "Amélie", "Ibrahim", "Camille", "Mohamed", "Sarah", "Kevin", "Fatou", "Nicolas",
           "Léa", "Samuel", "Chloé", "Yanis", "Inès", "Olivier", "Mariam", "Gabriel", "Julie", "Daniel",
           "Priya", "Arjun", "Emma", "Thomas", "Nadia", "Raphaël", "Sophie", "Jonathan", "Aminata", "Maxime",
           "Laurence", "Karim", "Anaïs", "Jérémie", "Rania", "Étienne", "Mélissa", "David", "Zoé", "Cédric"]
NOMS = ["Tremblay", "Gagnon", "Roy", "Côté", "Bouchard", "Diallo", "Nguyen", "Patel", "Lavoie", "Mpiana",
        "Ouellet", "Fortin", "Traoré", "Gauthier", "Morin", "Singh", "Bélanger", "Kouassi", "Pelletier", "Lefebvre",
        "Haddad", "Cloutier", "Ndiaye", "Simard", "Bergeron", "Doli", "Poirier", "Sharma", "Leclerc", "Moreau",
        "Beaulieu", "Cissé", "Fournier", "Lapointe", "Benali", "Girard", "Mukendi", "Paquette", "Rousseau", "Camara"]


def attribuer_identites(tableau: pd.DataFrame, generateur) -> pd.DataFrame:
    """Ajoute un nom fictif (prénom selon le genre) et un numéro d'étudiant unique à 7 chiffres (format 27xxxxx)."""
    tableau = tableau.copy()
    numeros = generateur.choice(np.arange(2_700_000, 2_800_000), size=len(tableau), replace=False)
    tableau["numero_etudiant"] = [str(numero) for numero in numeros]
    noms_complets = [f"{generateur.choice(PRENOMS_PAR_GENRE[genre])} {generateur.choice(NOMS)}" for genre in tableau["gender"]]
    tableau["nom"] = noms_complets
    return tableau


def generer_registre(chemin_donnees: Path = CHEMIN_DONNEES_PAR_DEFAUT, chemin_sortie: Path = CHEMIN_REGISTRE) -> int:
    generateur = np.random.default_rng(GRAINE_ALEATOIRE)
    donnees = pd.read_csv(chemin_donnees)
    donnees["primary_ai_tools_used"] = donnees["primary_ai_tools_used"].fillna("Aucun")   # même recodage qu'à l'entraînement
    echantillon = donnees.sample(n=min(NOMBRE_ETUDIANTS, len(donnees)), random_state=GRAINE_ALEATOIRE)

    echantillon = attribuer_identites(echantillon, generateur)
    registre = []
    for _, ligne in echantillon.iterrows():
        etudiant = {"numero_etudiant": ligne["numero_etudiant"], "nom": ligne["nom"]}
        for colonne in COLONNES_VOLET1:
            valeur = ligne[colonne]
            etudiant[colonne] = None if pd.isna(valeur) else (valeur.item() if hasattr(valeur, "item") else valeur)
        registre.append(etudiant)

    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    chemin_sortie.write_text(json.dumps(registre, ensure_ascii=False, indent=1), encoding="utf-8")
    # Version complète du jeu de données avec un nom et un numéro pour chaque étudiant (pour l'équipe)
    complet = attribuer_identites(donnees, np.random.default_rng(GRAINE_ALEATOIRE + 1))
    complet.to_csv(chemin_donnees.parent / "donnees_etudiants_avec_identites.csv", index=False, encoding="utf-8")
    return len(registre)


if __name__ == "__main__":
    nombre = generer_registre()
    print(f"{nombre} étudiants écrits dans {CHEMIN_REGISTRE}")
