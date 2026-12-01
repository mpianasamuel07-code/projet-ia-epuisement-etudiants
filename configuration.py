# configuration.py
# Un seul endroit pour les colonnes, les valeurs permises et les règles du projet.
# Utilisé par l'entraînement (modele/), l'API (main.py) et les tests (test/).
# Si le dictionnaire de données change, on modifie ici et c'est tout.

from pathlib import Path

DOSSIER_RACINE = Path(__file__).resolve().parent

CHEMIN_MODELE_VOLET1 = DOSSIER_RACINE / "modeles_serialises" / "volet1_risque_epuisement"
CHEMIN_MODELE_VOLET2 = DOSSIER_RACINE / "modeles_serialises" / "volet2_soutien"
CHEMIN_DONNEES_PAR_DEFAUT = DOSSIER_RACINE / "modele" / "data" / "donnees_etudiants.csv"

# ----- Colonnes (26 variables explicatives du volet 1, voir cahier de charges, section 10.1) -----
COLONNES_NUMERIQUES = [
    "age", "year_of_study",
    "daily_ai_tool_usage_hrs", "ai_replaces_own_thinking_score", "ai_dependency_score",
    "placement_anxiety_score", "fear_of_job_loss_to_ai", "interview_anxiety_score",
    "career_clarity_score", "resume_confidence_score",
    "internship_experience", "weekly_job_application_count", "skill_development_courses_taken",
    "daily_study_hours", "self_learning_hours_per_week", "social_media_hrs_per_day",
    "sleep_hours", "stress_level", "motivation_score",
]

# Ordinales : l'ordre des valeurs compte (du plus petit au plus grand)
CATEGORIES_ORDINALES = {
    "college_tier": ["Tier 3", "Tier 2", "Tier 1"],
    "uses_ai_for_assignments": ["Never", "Rarely", "Sometimes", "Frequently", "Always"],
}
COLONNES_ORDINALES = list(CATEGORIES_ORDINALES)

# Nominales : pas d'ordre (OneHotEncoder)
VALEURS_NOMINALES = {
    "gender": ["Male", "Female", "Non-binary"],
    "degree_type": ["B.Tech/B.E.", "B.Sc/B.A/B.Com", "M.Tech/M.Sc", "MBA"],
    "stream": ["CS/IT", "Engineering (Non-CS)", "Commerce/Management", "Arts/Sciences"],
    "urban_or_rural": ["Urban", "Rural"],
    "primary_ai_tools_used": ["ChatGPT", "Gemini", "Claude", "Perplexity", "GitHub Copilot", "Aucun"],
}
COLONNES_NOMINALES = list(VALEURS_NOMINALES)

COLONNES_VOLET1 = COLONNES_NUMERIQUES + COLONNES_ORDINALES + COLONNES_NOMINALES   # 26 variables
COLONNES_VOLET2 = COLONNES_VOLET1 + ["burnout_score"]                              # 27 variables

# ----- Cibles et règles -----
COLONNE_SCORE_EPUISEMENT = "burnout_score"
COLONNE_CIBLE_SOUTIEN = "seeks_career_counseling"
NOMS_NIVEAUX_RISQUE = {0: "Faible", 1: "Moyen", 2: "Élevé"}
SEUIL_DECISION_SOUTIEN = 0.50   # seuil final du volet 2 (journal de projet, Jalon 2)
GRAINE_ALEATOIRE = 42


def convertir_score_en_niveau(score_epuisement: float) -> int:
    """burnout_level : 0 = Faible (1 à 4), 1 = Moyen (5 à 6), 2 = Élevé (7 à 10)."""
    if score_epuisement <= 4:
        return 0
    if score_epuisement <= 6:
        return 1
    return 2
