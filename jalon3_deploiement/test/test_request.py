# test/test_request.py
# Appelle l'API (locale ou déployée) comme le ferait le tableau de bord.
# Usage :  python test/test_request.py [URL_DE_BASE]      (par défaut : http://127.0.0.1:8000)

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exemples import ETUDIANT_FAIBLE_RISQUE, ETUDIANT_RISQUE_ELEVE

url_base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")

# Test du endpoint d'accueil
reponse = requests.get(f"{url_base}/api")
print("Réponse du endpoint d'accueil:", reponse.text)

# Test du endpoint de santé
reponse = requests.get(f"{url_base}/sante")
print("Réponse du endpoint de santé:", reponse.text)

# Volet 1 : niveau de risque, pour deux profils
for nom_profil, profil in [("faible risque", ETUDIANT_FAIBLE_RISQUE), ("risque élevé", ETUDIANT_RISQUE_ELEVE)]:
    reponse = requests.post(f"{url_base}/predire", json=profil)
    print(f"Volet 1 ({nom_profil}) :", reponse.status_code, reponse.text)

# Volet 2 : propension à consulter (demande aussi le burnout_score)
reponse = requests.post(f"{url_base}/predire-soutien", json={**ETUDIANT_RISQUE_ELEVE, "burnout_score": 9})
print("Volet 2 :", reponse.status_code, reponse.text)

# Données invalides : doit retourner 400
reponse = requests.post(f"{url_base}/predire", json={**ETUDIANT_FAIBLE_RISQUE, "stress_level": 99})
print("Données invalides (400 attendu) :", reponse.status_code)
