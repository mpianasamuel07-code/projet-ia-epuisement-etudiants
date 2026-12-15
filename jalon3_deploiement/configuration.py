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


# ----- Affichage (page de démonstration) -----
CHEMIN_METRIQUES = DOSSIER_RACINE / "modeles_serialises" / "metriques.json"
CHEMIN_PAGE_ACCUEIL = DOSSIER_RACINE / "pages" / "index.html"

LIBELLES_FRANCAIS = {
    "age": "Âge",
    "gender": "Genre",
    "degree_type": "Type de diplôme",
    "stream": "Filière",
    "year_of_study": "Année d'études (1 à 4)",
    "college_tier": "Niveau de l'établissement",
    "urban_or_rural": "Milieu",
    "daily_ai_tool_usage_hrs": "Heures d'IA par jour",
    "primary_ai_tools_used": "Outil d'IA principal",
    "uses_ai_for_assignments": "Usage de l'IA pour les travaux",
    "ai_replaces_own_thinking_score": "L'IA remplace la réflexion personnelle (1 à 5)",
    "ai_dependency_score": "Dépendance à l'IA (1 à 10)",
    "placement_anxiety_score": "Anxiété liée au placement (1 à 10)",
    "fear_of_job_loss_to_ai": "Peur de perdre son emploi à cause de l'IA (1 à 5)",
    "interview_anxiety_score": "Anxiété liée aux entrevues (1 à 10)",
    "career_clarity_score": "Clarté du projet de carrière (1 à 10)",
    "resume_confidence_score": "Confiance dans son CV (1 à 5)",
    "internship_experience": "Expérience de stage (0 à 4)",
    "weekly_job_application_count": "Candidatures par semaine (0 à 35)",
    "skill_development_courses_taken": "Cours de développement de compétences (0 à 10)",
    "daily_study_hours": "Heures d'étude par jour",
    "self_learning_hours_per_week": "Heures d'autoapprentissage par semaine",
    "social_media_hrs_per_day": "Heures de réseaux sociaux par jour",
    "sleep_hours": "Heures de sommeil par jour",
    "stress_level": "Niveau de stress (1 à 10)",
    "motivation_score": "Niveau de motivation (1 à 10)",
    "burnout_score": "Score d'épuisement (1 à 10)",
}

GROUPES_FORMULAIRE = [
    ("Profil", ["age", "gender", "degree_type", "stream", "year_of_study", "college_tier", "urban_or_rural"]),
    ("Usage de l'IA", ["daily_ai_tool_usage_hrs", "primary_ai_tools_used", "uses_ai_for_assignments",
                       "ai_replaces_own_thinking_score", "ai_dependency_score"]),
    ("Carrière", ["placement_anxiety_score", "fear_of_job_loss_to_ai", "interview_anxiety_score",
                  "career_clarity_score", "resume_confidence_score"]),
    ("Préparation", ["internship_experience", "weekly_job_application_count", "skill_development_courses_taken"]),
    ("Habitudes et état psychologique", ["daily_study_hours", "self_learning_hours_per_week",
                                          "social_media_hrs_per_day", "sleep_hours", "stress_level", "motivation_score"]),
]

# Règle de type de soutien : groupes de facteurs du cahier de charges (hypothèse de conception, à valider au Jalon 3)
GROUPES_TYPE_SOUTIEN = {
    "Soutien psychologique": ["stress_level", "motivation_score", "sleep_hours"],
    "Soutien carrière": ["placement_anxiety_score", "interview_anxiety_score",
                         "career_clarity_score", "resume_confidence_score"],
    "Encadrement de l'usage de l'IA": ["ai_dependency_score", "ai_replaces_own_thinking_score"],
}

# ----- Tableau de bord du personnel -----
CHEMIN_REGISTRE = DOSSIER_RACINE / "registre" / "registre_etudiants.json"
CHEMIN_PAGE_TABLEAU_DE_BORD = DOSSIER_RACINE / "pages" / "tableau_de_bord.html"

# Indice de risque continu (0 à 100) : 0 = sûrement « Faible », 100 = sûrement « Élevé ». Bouge à chaque changement de variable.
POIDS_INDICE_RISQUE = {0: 0.0, 1: 0.5, 2: 1.0}
# Score d'épuisement typique de chaque niveau (milieu de 1–4, 5–6, 7–10) : sert à estimer burnout_score pour le volet 2
SCORE_EPUISEMENT_TYPIQUE = {0: 2.5, 1: 5.5, 2: 8.5}
