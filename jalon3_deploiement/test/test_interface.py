# test/test_interface.py
# Tests de l'interface simplifiée : niveaux d'aide, échelles en mots, endpoints.
# Usage depuis la racine :  python -m pytest test -v

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from configuration import (
    COLONNES_VOLET1, ETAPES_INTERFACE, MOTS_PAR_VARIABLE, VALEURS_PAR_DEFAUT, VARIABLES_INTERFACE,
    calculer_niveau_aide, mot_le_plus_proche,
)
from exemples import ETUDIANT_FAIBLE_RISQUE, ETUDIANT_RISQUE_ELEVE
from main import DonneesEtudiant, app

client_de_test = app.test_client()


@pytest.mark.parametrize("probabilite, code_attendu", [
    (0.0, "aucun_signe"), (0.49, "aucun_signe"), (0.50, "a_surveiller"), (0.749, "a_surveiller"),
    (0.75, "recommande"), (0.849, "recommande"), (0.85, "urgent"), (1.0, "urgent"),
])
def test_niveaux_d_aide_aux_limites(probabilite, code_attendu):
    assert calculer_niveau_aide(probabilite)["code"] == code_attendu


def test_probabilite_hors_limites_refusee():
    with pytest.raises(ValueError):
        calculer_niveau_aide(-0.1)


def test_chaque_niveau_a_un_texte_d_action_et_une_icone():
    for probabilite in (0.1, 0.6, 0.8, 0.9):
        niveau = calculer_niveau_aide(probabilite)
        assert niveau["titre"] and niveau["icone"] and niveau["action"]


def test_predire_renvoie_le_niveau_d_aide():
    resultats = client_de_test.post("/predire", json=ETUDIANT_RISQUE_ELEVE).get_json()["resultats"]
    assert resultats["niveau_aide"]["probabilite_eleve"] == pytest.approx(resultats["probabilites"]["Élevé"], abs=0.0001)
    assert resultats["niveau_aide"]["code"] == calculer_niveau_aide(resultats["probabilites"]["Élevé"])["code"]


def test_le_niveau_d_aide_suit_le_risque_et_non_le_volet_2():
    eleve = client_de_test.post("/predire", json=ETUDIANT_RISQUE_ELEVE).get_json()["resultats"]["niveau_aide"]
    faible = client_de_test.post("/predire", json=ETUDIANT_FAIBLE_RISQUE).get_json()["resultats"]["niveau_aide"]
    assert eleve["probabilite_eleve"] > faible["probabilite_eleve"]
    assert faible["code"] == "aucun_signe"
    assert eleve["code"] in ("recommande", "urgent")


def test_chaque_mot_donne_une_valeur_acceptee_par_la_validation():
    for variable in VARIABLES_INTERFACE:
        for mot, valeur in MOTS_PAR_VARIABLE[variable]:
            donnees = {**VALEURS_PAR_DEFAUT, variable: valeur}
            DonneesEtudiant(**donnees)   # lève une erreur si la valeur sort des bornes permises


def test_les_valeurs_des_mots_sont_dans_l_ordre_croissant():
    for variable in VARIABLES_INTERFACE:
        valeurs = [valeur for _, valeur in MOTS_PAR_VARIABLE[variable]]
        if not isinstance(valeurs[0], str):
            assert valeurs == sorted(valeurs) and len(set(valeurs)) == len(valeurs), variable


def test_pas_de_chiffre_dans_les_libelles_des_mots():
    for _, questions in ETAPES_INTERFACE:
        for _, libelle, mots in questions:
            assert not any(caractere.isdigit() for caractere in libelle + "".join(mot for mot, _ in mots))


def test_les_valeurs_par_defaut_couvrent_les_26_variables_et_sont_valides():
    assert set(VALEURS_PAR_DEFAUT) == set(COLONNES_VOLET1)
    DonneesEtudiant(**VALEURS_PAR_DEFAUT)


def test_mot_le_plus_proche():
    assert mot_le_plus_proche("stress_level", 8) == "Très élevé"
    assert mot_le_plus_proche("stress_level", 5) == "Moyen"
    assert mot_le_plus_proche("uses_ai_for_assignments", "Always") == "Toujours"
    assert mot_le_plus_proche("daily_ai_tool_usage_hrs", 0.0) == "Presque pas"


def test_chaque_mot_passe_dans_l_api():
    for variable in VARIABLES_INTERFACE:
        for _, valeur in MOTS_PAR_VARIABLE[variable]:
            reponse = client_de_test.post("/predire", json={**VALEURS_PAR_DEFAUT, variable: valeur})
            assert reponse.status_code == 200, (variable, valeur)


def test_plus_de_stress_donne_plus_de_risque():
    probabilites = []
    for _, valeur in MOTS_PAR_VARIABLE["stress_level"]:
        resultats = client_de_test.post("/predire", json={**VALEURS_PAR_DEFAUT, "stress_level": valeur}).get_json()["resultats"]
        probabilites.append(resultats["probabilites"]["Élevé"])
    assert probabilites == sorted(probabilites)


def test_page_et_description_de_l_interface():
    page = client_de_test.get("/interface")
    assert page.status_code == 200 and "pas un diagnostic" in page.get_data(as_text=True)
    description = client_de_test.get("/api/interface").get_json()
    assert [etape["titre"] for etape in description["etapes"]] == ["Vie", "Utilisation de l'IA"]
    assert len(description["niveaux_aide"]) == 4 and set(description["valeurs_par_defaut"]) == set(COLONNES_VOLET1)


def test_au_plus_douze_questions():
    assert 1 <= len(VARIABLES_INTERFACE) <= 12


def test_registre_et_fiche_donnent_le_niveau_d_aide_et_les_reponses_en_mots():
    registre = client_de_test.get("/api/registre").get_json()["etudiants"]
    assert all("niveau_aide" in etudiant for etudiant in registre)
    fiche = client_de_test.get(f"/api/etudiants/{registre[0]['numero_etudiant']}").get_json()
    assert set(fiche["variables"]) == set(COLONNES_VOLET1)
    assert fiche["reponses_en_mots"] and all(isinstance(mot, str) for mot in fiche["reponses_en_mots"].values())
    # la fiche renvoyée peut être renvoyée telle quelle au modèle
    donnees = {nom: valeur for nom, valeur in fiche["variables"].items() if valeur is not None}
    assert client_de_test.post("/predire", json=donnees).status_code == 200
