# test/client_streamlit.py
# Client Streamlit : charger un CSV d'étudiants, appeler l'API et afficher le niveau de risque.
# Ce sera la base du prototype de tableau de bord (Jalon 3).
# Usage :  streamlit run test/client_streamlit.py

import os

import pandas as pd
import requests
import streamlit as st

URL_PAR_DEFAUT = os.environ.get("URL_API", "http://127.0.0.1:8000")

COLONNES_A_RETIRER = ["student_id", "burnout_score", "seeks_career_counseling", "overall_career_readiness_score"]


def envoyer_pour_prediction(url_base, donnees):
    """Envoie une ligne à l'API et retourne le JSON de la réponse (ou None si erreur)."""
    reponse = requests.post(f"{url_base}/predire", json=donnees, timeout=30)
    return reponse.json() if reponse.status_code == 200 else None


def main():
    st.title("Détection du risque d'épuisement des étudiants")
    st.caption("Estimation pour orienter le soutien. Ce n'est pas un diagnostic.")
    url_base = st.sidebar.text_input("URL de l'API", URL_PAR_DEFAUT).rstrip("/")

    fichier = st.file_uploader("Choisissez un fichier CSV d'étudiants", type="csv")
    if fichier is None:
        return
    donnees = pd.read_csv(fichier)
    st.write("Données chargées :", donnees.head())

    if st.button("Prédire"):
        lignes_resultat = []
        for _, ligne in donnees.head(200).iterrows():           # limite pour garder l'API rapide
            donnees_api = ligne.drop(labels=COLONNES_A_RETIRER, errors="ignore")
            donnees_api = donnees_api.astype(object).where(donnees_api.notna(), None).to_dict()
            resultat = envoyer_pour_prediction(url_base, donnees_api)
            if resultat:
                lignes_resultat.append({"niveau_risque": resultat["resultats"]["niveau_risque"],
                                        "probabilite_elevee": resultat["resultats"]["probabilites"]["Élevé"]})
            else:
                lignes_resultat.append({"niveau_risque": "Erreur", "probabilite_elevee": None})
        tableau_resultats = pd.DataFrame(lignes_resultat)
        st.write("Prédictions :", tableau_resultats)
        st.bar_chart(tableau_resultats["niveau_risque"].value_counts())


if __name__ == "__main__":
    main()
