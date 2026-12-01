# main.py
# API Flask du projet « Détection du niveau de risque d'épuisement chez les étudiants ».
# Deux endpoints de prédiction, un par volet du projet :
#   POST /predire           -> volet 1 : niveau de risque d'épuisement (Faible, Moyen, Élevé)
#   POST /predire-soutien   -> volet 2 : propension à consulter un conseiller (oui / non)
# Résultat = estimation statistique pour orienter le soutien. Ce n'est PAS un diagnostic.

import json
import logging
import math
import os
import sys
from datetime import datetime, timezone
from typing import Literal, Optional

import mlflow.sklearn                       # relire les modèles sérialisés avec MLflow
import pandas as pd                         # transformer les données en DataFrame pour le modèle
from flask import Flask, jsonify, request, send_file   # Flask : micro-framework web
from pydantic import BaseModel, Field, ValidationError   # Pydantic : validation des données reçues

from configuration import (
    CATEGORIES_ORDINALES, CHEMIN_MODELE_VOLET1, CHEMIN_MODELE_VOLET2, CHEMIN_PAGE_ACCUEIL, CHEMIN_PAGE_TABLEAU_DE_BORD, CHEMIN_REGISTRE, COLONNES_VOLET1,
    COLONNES_VOLET2, GROUPES_FORMULAIRE, LIBELLES_FRANCAIS, NOMS_NIVEAUX_RISQUE, POIDS_INDICE_RISQUE,
    SCORE_EPUISEMENT_TYPIQUE, SEUIL_DECISION_SOUTIEN,
    VALEURS_NOMINALES,
)
from exemples_demo import EXEMPLES_ETUDIANTS
from explication import calculer_contributions, lister_facteurs_principaux, suggerer_type_de_soutien

AVERTISSEMENT = "Estimation statistique pour orienter le soutien. Ce n'est pas un diagnostic."

# Les journaux vont dans la sortie standard : Docker et Cloud Run les récupèrent tels quels
gestionnaire_journal = logging.StreamHandler(sys.stdout)
journal_requetes = logging.getLogger("requetes")
journal_requetes.addHandler(gestionnaire_journal)
journal_requetes.setLevel(logging.INFO)
journal_requetes.propagate = False

# Les modèles sont chargés UNE SEULE FOIS au démarrage (pas à chaque requête)
modele_risque = mlflow.sklearn.load_model(str(CHEMIN_MODELE_VOLET1))
modele_soutien = mlflow.sklearn.load_model(str(CHEMIN_MODELE_VOLET2))

app = Flask(__name__)
app.json.ensure_ascii = False   # accents lisibles (é au lieu de \u00e9) dans les réponses JSON


# ------------------------------------------------------------------
# Registre des étudiants (tableau de bord du personnel)
# Le risque est calculé par le modèle au démarrage, pour tout le registre d'un coup.
# ------------------------------------------------------------------
def libeller_programme(etudiant: dict) -> str:
    return f"{etudiant['degree_type']} – {etudiant['stream']}"


def charger_registre() -> tuple:
    if not CHEMIN_REGISTRE.exists():
        return [], pd.DataFrame()
    etudiants = json.loads(CHEMIN_REGISTRE.read_text(encoding="utf-8"))
    tableau = pd.DataFrame(etudiants).astype({"primary_ai_tools_used": object})
    tableau = tableau.reindex(columns=["numero_etudiant", "nom"] + COLONNES_VOLET1)
    tableau[COLONNES_VOLET1] = tableau[COLONNES_VOLET1].astype(object).where(tableau[COLONNES_VOLET1].notna(), math.nan)
    for colonne in COLONNES_VOLET1:
        if colonne in tableau and tableau[colonne].map(lambda v: isinstance(v, (int, float))).all():
            tableau[colonne] = pd.to_numeric(tableau[colonne])
    probabilites = modele_risque.predict_proba(tableau[COLONNES_VOLET1])
    resume = []
    for position, etudiant in enumerate(etudiants):
        probabilites_etudiant = probabilites[position]
        code_niveau = int(modele_risque.classes_[probabilites_etudiant.argmax()])
        resume.append({
            "numero_etudiant": etudiant["numero_etudiant"], "nom": etudiant["nom"],
            "programme": libeller_programme(etudiant), "filiere": etudiant["stream"],
            "annee": etudiant["year_of_study"], "age": etudiant["age"],
            "niveau_risque": NOMS_NIVEAUX_RISQUE[code_niveau],
            "probabilites": {NOMS_NIVEAUX_RISQUE[int(classe)]: round(float(probabilite), 4)
                             for classe, probabilite in zip(modele_risque.classes_, probabilites_etudiant)},
        })
    return resume, tableau


resume_registre, tableau_registre = charger_registre()


# ------------------------------------------------------------------
# Schémas d'entrée (Pydantic) : types, bornes et valeurs permises
# Les bornes viennent du dictionnaire de données du cahier de charges.
# ------------------------------------------------------------------
class DonneesEtudiant(BaseModel):
    # Profil
    age: int = Field(ge=18, le=28)
    gender: Literal[tuple(VALEURS_NOMINALES["gender"])]
    degree_type: Literal[tuple(VALEURS_NOMINALES["degree_type"])]
    stream: Literal[tuple(VALEURS_NOMINALES["stream"])]
    year_of_study: int = Field(ge=1, le=4)
    college_tier: Literal[tuple(CATEGORIES_ORDINALES["college_tier"])]
    urban_or_rural: Literal[tuple(VALEURS_NOMINALES["urban_or_rural"])]
    # Usage de l'IA
    daily_ai_tool_usage_hrs: float = Field(ge=0, le=24)
    primary_ai_tools_used: Literal[tuple(VALEURS_NOMINALES["primary_ai_tools_used"])] = "Aucun"
    uses_ai_for_assignments: Literal[tuple(CATEGORIES_ORDINALES["uses_ai_for_assignments"])]
    ai_replaces_own_thinking_score: int = Field(ge=1, le=5)
    ai_dependency_score: int = Field(ge=1, le=10)
    # Carrière
    placement_anxiety_score: int = Field(ge=1, le=10)
    fear_of_job_loss_to_ai: int = Field(ge=1, le=5)
    interview_anxiety_score: int = Field(ge=1, le=10)
    career_clarity_score: int = Field(ge=1, le=10)
    resume_confidence_score: int = Field(ge=1, le=5)
    # Préparation
    internship_experience: int = Field(ge=0, le=4)
    weekly_job_application_count: int = Field(ge=0, le=35)
    skill_development_courses_taken: int = Field(ge=0, le=10)
    # Habitudes et état psychologique (les 3 premières peuvent manquer : le pipeline les impute)
    daily_study_hours: float = Field(ge=0, le=24)
    self_learning_hours_per_week: Optional[float] = Field(default=None, ge=0, le=168)
    social_media_hrs_per_day: Optional[float] = Field(default=None, ge=0, le=24)
    sleep_hours: Optional[float] = Field(default=None, ge=0, le=24)
    stress_level: int = Field(ge=1, le=10)
    motivation_score: int = Field(ge=1, le=10)


class DonneesSoutien(DonneesEtudiant):
    """Volet 2 : mêmes variables + le score d'épuisement (variable explicative du volet 2).
    Pour un nouvel étudiant ce score est inconnu : s'il est absent, l'API l'estime avec le modèle du volet 1."""
    burnout_score: Optional[float] = Field(default=None, ge=1, le=10)


def estimer_score_epuisement(tableau_volet1: pd.DataFrame) -> float:
    """Score d'épuisement attendu = moyenne des scores typiques de chaque niveau, pondérée par les probabilités du volet 1."""
    probabilites = modele_risque.predict_proba(tableau_volet1)[0]
    score = sum(float(probabilite) * SCORE_EPUISEMENT_TYPIQUE[int(classe)]
                for classe, probabilite in zip(modele_risque.classes_, probabilites))
    return round(score, 2)


def calculer_indice_risque(classes, probabilites) -> float:
    return round(100 * sum(float(probabilite) * POIDS_INDICE_RISQUE[int(classe)]
                           for classe, probabilite in zip(classes, probabilites)), 1)


def construire_tableau(donnees: BaseModel, colonnes: list) -> pd.DataFrame:
    """Une ligne pour le modèle. Une valeur manquante devient NaN (le pipeline l'impute)."""
    valeurs = {nom: (math.nan if valeur is None else valeur) for nom, valeur in donnees.model_dump().items()}
    return pd.DataFrame([valeurs])[colonnes]


def enregistrer_requete(endpoint: str, donnees: dict, resultat: dict) -> None:
    """Une ligne JSON par requête (surveillance). Aucun identifiant d'étudiant n'est reçu ni gardé."""
    journal_requetes.info(json.dumps({
        "horodatage": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint, "donnees": donnees, "resultat": resultat,
    }, ensure_ascii=False))


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
@app.route("/", methods=["GET"])
def page_accueil():
    """Page de démonstration : formulaire, résultat expliqué, objectifs des Jalons 1 et 2."""
    return send_file(CHEMIN_PAGE_ACCUEIL, mimetype="text/html")


@app.route("/api", methods=["GET"])
def accueil():
    """Message d'accueil JSON pour vérifier que l'API fonctionne."""
    return jsonify({"message": "Bienvenue sur l'API de détection du risque d'épuisement étudiant"})


@app.route("/formulaire", methods=["GET"])
def decrire_formulaire():
    """Décrit les champs (type, bornes, choix) et les exemples : la page construit son formulaire avec ça."""
    proprietes = DonneesSoutien.model_json_schema()["properties"]
    groupes = []
    for titre_groupe, variables in GROUPES_FORMULAIRE:
        champs = []
        for variable in variables:
            propriete = proprietes[variable]
            if "enum" in propriete:
                champs.append({"nom": variable, "libelle": LIBELLES_FRANCAIS[variable],
                               "type": "choix", "choix": propriete["enum"],
                               "defaut": propriete.get("default")})
            else:
                borne_min, borne_max = propriete.get("minimum"), propriete.get("maximum")
                if borne_min is None:   # champ Optional : bornes dans anyOf
                    for option in propriete.get("anyOf", []):
                        borne_min, borne_max = option.get("minimum"), option.get("maximum")
                champs.append({"nom": variable, "libelle": LIBELLES_FRANCAIS[variable], "type": "nombre",
                               "min": borne_min, "max": borne_max,
                               "entier": propriete.get("type") == "integer",
                               "facultatif": variable in ("self_learning_hours_per_week",
                                                          "social_media_hrs_per_day", "sleep_hours")})
        groupes.append({"titre": titre_groupe, "champs": champs})
    return jsonify({"groupes": groupes, "exemples": EXEMPLES_ETUDIANTS,
                    "libelle_burnout_score": LIBELLES_FRANCAIS["burnout_score"]})


@app.route("/tableau-de-bord", methods=["GET"])
def page_tableau_de_bord():
    """Interface du personnel : liste des étudiants avec leur niveau de risque calculé par le modèle."""
    return send_file(CHEMIN_PAGE_TABLEAU_DE_BORD, mimetype="text/html")


@app.route("/api/registre", methods=["GET"])
def lister_registre():
    """Liste des étudiants du registre (noms fictifs) avec le niveau de risque prédit."""
    return jsonify({"etudiants": resume_registre, "nombre": len(resume_registre)})


@app.route("/api/etudiants/<numero_etudiant>", methods=["GET"])
def detailler_etudiant(numero_etudiant):
    """Fiche d'un étudiant : profil, probabilités et facteurs qui expliquent son niveau de risque."""
    positions = [i for i, e in enumerate(resume_registre) if e["numero_etudiant"] == numero_etudiant]
    if not positions:
        return jsonify({"erreur": "Étudiant introuvable"}), 404
    position = positions[0]
    tableau_etudiant = tableau_registre.iloc[[position]][COLONNES_VOLET1].reset_index(drop=True)
    contributions = calculer_contributions(modele_risque, tableau_etudiant)
    fiche = dict(resume_registre[position])
    fiche["facteurs_principaux"] = lister_facteurs_principaux(contributions, tableau_etudiant)
    fiche["type_soutien_suggere"] = suggerer_type_de_soutien(contributions) if fiche["niveau_risque"] == "Élevé" else None
    fiche["profil"] = {LIBELLES_FRANCAIS[nom]: (None if pd.isna(valeur) else (valeur.item() if hasattr(valeur, "item") else valeur))
                       for nom, valeur in tableau_etudiant.iloc[0].items()}
    fiche["avertissement"] = AVERTISSEMENT
    return jsonify(fiche)


@app.route("/sante", methods=["GET"])
def verifier_sante():
    """Utilisé pour vérifier que l'API tourne et que les deux modèles sont chargés."""
    return jsonify({"statut": "ok", "volet1_charge": modele_risque is not None,
                    "volet2_charge": modele_soutien is not None})


@app.route("/predire", methods=["POST"])
def predire():
    """Volet 1 : valide le JSON, prédit le niveau de risque et les probabilités par niveau."""
    donnees_json = request.get_json(silent=True)
    if not donnees_json:
        return jsonify({"erreur": "Aucun JSON fourni"}), 400
    try:
        donnees = DonneesEtudiant(**donnees_json)
        tableau = construire_tableau(donnees, COLONNES_VOLET1)

        code_niveau = int(modele_risque.predict(tableau)[0])
        probabilites = modele_risque.predict_proba(tableau)[0]
        contributions = calculer_contributions(modele_risque, tableau)
        facteurs = lister_facteurs_principaux(contributions, tableau)

        resultats = {
            "burnout_level": code_niveau,
            "niveau_risque": NOMS_NIVEAUX_RISQUE[code_niveau],
            "probabilites": {NOMS_NIVEAUX_RISQUE[int(classe)]: round(float(probabilite), 4)
                             for classe, probabilite in zip(modele_risque.classes_, probabilites)},
            "indice_risque": calculer_indice_risque(modele_risque.classes_, probabilites),
            "facteurs_principaux": facteurs,
            "type_soutien_suggere": suggerer_type_de_soutien(contributions) if code_niveau == 2 else None,
            "avertissement": AVERTISSEMENT,
        }
        enregistrer_requete("/predire", donnees.model_dump(), {"niveau_risque": resultats["niveau_risque"]})
        return jsonify({"resultats": resultats})
    except ValidationError as erreur_validation:
        return jsonify({"erreur": erreur_validation.errors(include_url=False, include_context=False, include_input=False)}), 400
    except Exception:
        app.logger.exception("Erreur pendant la prédiction du volet 1")
        return jsonify({"erreur": "Erreur interne pendant la prédiction"}), 500


@app.route("/predire-soutien", methods=["POST"])
def predire_soutien():
    """Volet 2 : probabilité que l'étudiant consulte un conseiller, avec le seuil de décision du projet."""
    donnees_json = request.get_json(silent=True)
    if not donnees_json:
        return jsonify({"erreur": "Aucun JSON fourni"}), 400
    try:
        donnees = DonneesSoutien(**donnees_json)
        score_fourni = donnees.burnout_score is not None
        if not score_fourni:   # nouvel étudiant : le score d'épuisement vient du volet 1, il n'est pas saisi à la main
            donnees.burnout_score = estimer_score_epuisement(construire_tableau(donnees, COLONNES_VOLET1))
        tableau = construire_tableau(donnees, COLONNES_VOLET2)

        probabilite_oui = float(modele_soutien.predict_proba(tableau)[0][1])
        consultera = probabilite_oui >= SEUIL_DECISION_SOUTIEN

        resultats = {
            "consultera_un_conseiller": bool(consultera),
            "probabilite_oui": round(probabilite_oui, 4),
            "score_epuisement_utilise": donnees.burnout_score,
            "score_epuisement_estime_par_le_modele": not score_fourni,
            "seuil_decision": SEUIL_DECISION_SOUTIEN,
            "avertissement": AVERTISSEMENT,
        }
        enregistrer_requete("/predire-soutien", donnees.model_dump(),
                            {"consultera_un_conseiller": resultats["consultera_un_conseiller"]})
        return jsonify({"resultats": resultats})
    except ValidationError as erreur_validation:
        return jsonify({"erreur": erreur_validation.errors(include_url=False, include_context=False, include_input=False)}), 400
    except Exception:
        app.logger.exception("Erreur pendant la prédiction du volet 2")
        return jsonify({"erreur": "Erreur interne pendant la prédiction"}), 500


# Point d'entrée pour le développement local (en production, gunicorn lance main:app)
if __name__ == "__main__":
    # Le mode debug est désactivé par défaut : DEBUG_FLASK=1 seulement en développement local
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)),
            debug=os.environ.get("DEBUG_FLASK") == "1")
