# test/test_api.py
# Tests automatiques de l'API, sans lancer le serveur (client de test de Flask).
# Usage depuis la racine :  python -m pytest test -v      (ou)      python test/test_api.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exemples import ETUDIANT_FAIBLE_RISQUE, ETUDIANT_RISQUE_ELEVE
from main import app

client_de_test = app.test_client()
NIVEAUX = ["Faible", "Moyen", "Élevé"]


def test_page_demonstration():
    assert client_de_test.get("/").status_code == 200
    assert client_de_test.get("/demonstration").status_code == 200
    reponse = client_de_test.get("/projet")
    assert reponse.status_code == 200 and "Jalon" in reponse.get_data(as_text=True)


def test_page_introuvable_lisible():
    reponse = client_de_test.get("/nexiste-pas", headers={"Accept": "text/html"})
    assert reponse.status_code == 404 and "Page introuvable" in reponse.get_data(as_text=True)
    assert "message" in client_de_test.get("/nexiste-pas").get_json() or "erreur" in client_de_test.get("/nexiste-pas").get_json()


def test_accueil_json():
    assert "Bienvenue" in client_de_test.get("/api").get_json()["message"]


def test_volet1_explique_le_resultat():
    resultats = client_de_test.post("/predire", json=ETUDIANT_RISQUE_ELEVE).get_json()["resultats"]
    assert 1 <= len(resultats["facteurs_principaux"]) <= 5
    assert {"libelle", "valeur", "effet", "poids"} <= set(resultats["facteurs_principaux"][0])


def test_formulaire_decrit_les_champs():
    description = client_de_test.get("/formulaire").get_json()
    assert sum(len(groupe["champs"]) for groupe in description["groupes"]) == 26 and description["exemples"]


def test_tableau_de_bord_et_registre():
    assert client_de_test.get("/tableau-de-bord").status_code == 200
    registre = client_de_test.get("/api/registre").get_json()
    assert registre["nombre"] > 0
    premier = registre["etudiants"][0]
    assert premier["niveau_risque"] in NIVEAUX and abs(sum(premier["probabilites"].values()) - 1) < 0.01


def test_fiche_etudiant():
    numero = client_de_test.get("/api/registre").get_json()["etudiants"][0]["numero_etudiant"]
    fiche = client_de_test.get(f"/api/etudiants/{numero}").get_json()
    assert fiche["facteurs_principaux"] and fiche["profil"]
    assert client_de_test.get("/api/etudiants/INCONNU").status_code == 404


def test_sante_deux_modeles_charges():
    reponse = client_de_test.get("/sante").get_json()
    assert reponse["volet1_charge"] and reponse["volet2_charge"]


def test_volet1_prediction_valide():
    reponse = client_de_test.post("/predire", json=ETUDIANT_RISQUE_ELEVE)
    assert reponse.status_code == 200
    resultats = reponse.get_json()["resultats"]
    assert resultats["niveau_risque"] in NIVEAUX
    assert abs(sum(resultats["probabilites"].values()) - 1) < 0.01


def test_volet1_profil_eleve_plus_risque_que_profil_faible():
    probabilite_elevee = client_de_test.post("/predire", json=ETUDIANT_RISQUE_ELEVE).get_json()["resultats"]["probabilites"]["Élevé"]
    probabilite_faible = client_de_test.post("/predire", json=ETUDIANT_FAIBLE_RISQUE).get_json()["resultats"]["probabilites"]["Élevé"]
    assert probabilite_elevee > probabilite_faible


def test_volet1_valeurs_manquantes_acceptees():
    donnees = {cle: valeur for cle, valeur in ETUDIANT_FAIBLE_RISQUE.items()
               if cle not in ["sleep_hours", "self_learning_hours_per_week", "primary_ai_tools_used"]}
    assert client_de_test.post("/predire", json=donnees).status_code == 200


def test_volet2_prediction_valide():
    reponse = client_de_test.post("/predire-soutien", json={**ETUDIANT_RISQUE_ELEVE, "burnout_score": 9})
    assert reponse.status_code == 200
    resultats = reponse.get_json()["resultats"]
    assert 0 <= resultats["probabilite_oui"] <= 1
    assert isinstance(resultats["consultera_un_conseiller"], bool)


def test_volet2_estime_le_score_d_epuisement_quand_absent():
    resultats = client_de_test.post("/predire-soutien", json=ETUDIANT_RISQUE_ELEVE).get_json()["resultats"]
    assert resultats["score_epuisement_estime_par_le_modele"] is True
    assert 1 <= resultats["score_epuisement_utilise"] <= 10


def test_score_estime_plus_haut_pour_etudiant_a_risque_eleve():
    faible = client_de_test.post("/predire-soutien", json=ETUDIANT_FAIBLE_RISQUE).get_json()["resultats"]
    eleve = client_de_test.post("/predire-soutien", json=ETUDIANT_RISQUE_ELEVE).get_json()["resultats"]
    assert eleve["score_epuisement_utilise"] > faible["score_epuisement_utilise"]


def test_indice_de_risque_bouge_avec_l_anxiete():
    base = dict(ETUDIANT_FAIBLE_RISQUE)
    indices = [client_de_test.post("/predire", json={**base, "placement_anxiety_score": valeur})
               .get_json()["resultats"]["indice_risque"] for valeur in (1, 10)]
    assert indices[1] > indices[0]


def test_champ_manquant_refuse():
    donnees = {cle: valeur for cle, valeur in ETUDIANT_FAIBLE_RISQUE.items() if cle != "stress_level"}
    assert client_de_test.post("/predire", json=donnees).status_code == 400


def test_valeur_hors_echelle_refusee():
    assert client_de_test.post("/predire", json={**ETUDIANT_FAIBLE_RISQUE, "stress_level": 99}).status_code == 400


def test_categorie_inconnue_refusee():
    assert client_de_test.post("/predire", json={**ETUDIANT_FAIBLE_RISQUE, "gender": "Inconnu"}).status_code == 400


def test_corps_vide_refuse():
    assert client_de_test.post("/predire").status_code == 400


if __name__ == "__main__":
    for nom_test, fonction_test in list(globals().items()):
        if nom_test.startswith("test_"):
            fonction_test()
            print("OK  ", nom_test)
