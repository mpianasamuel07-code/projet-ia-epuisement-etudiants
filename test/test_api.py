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


def test_accueil():
    assert client_de_test.get("/").status_code == 200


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


def test_volet2_exige_burnout_score():
    assert client_de_test.post("/predire-soutien", json=ETUDIANT_RISQUE_ELEVE).status_code == 400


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
