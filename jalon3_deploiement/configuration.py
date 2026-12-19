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
CHEMIN_PAGE_ACCUEIL = DOSSIER_RACINE / "pages" / "interface.html"   # « / » = l'interface simple
CHEMIN_PAGE_PROJET = DOSSIER_RACINE / "pages" / "projet.html"
CHEMIN_PAGE_INTERFACE = DOSSIER_RACINE / "pages" / "interface.html"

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


# ----- Niveaux d'aide (interface simplifiée) -----
# Basés sur la probabilité du niveau « Élevé » du volet 1. Les seuils sont modifiables ici.
# Ils sont une proposition de l'équipe, pas un résultat statistique : à valider avec la professeure.
NIVEAUX_AIDE = [
    # (seuil minimum de probabilité « Élevé », code, titre, icône, texte d'action)
    (0.85, "urgent", "Consultation urgente", "🚨",
     "Contacter le service d'aide aux étudiants dès cette semaine."),
    (0.75, "recommande", "Consultation recommandée", "⚠️",
     "Proposer un rendez-vous avec un conseiller ou une conseillère."),
    (0.50, "a_surveiller", "À surveiller", "👀",
     "Prendre des nouvelles de l'étudiant et refaire le point dans quelques semaines."),
    (0.00, "aucun_signe", "Aucun signe préoccupant", "✅",
     "Aucune action particulière."),
]


def calculer_niveau_aide(probabilite_eleve: float) -> dict:
    """Une probabilité pile sur un seuil tombe dans le niveau le plus haut (0,50 -> « À surveiller »)."""
    for seuil, code, titre, icone, texte_action in NIVEAUX_AIDE:
        if probabilite_eleve >= seuil:
            return {"code": code, "titre": titre, "icone": icone, "action": texte_action,
                    "probabilite_eleve": round(float(probabilite_eleve), 4)}
    raise ValueError("La probabilité doit être comprise entre 0 et 1.")


# ----- Questions de l'interface simplifiée -----
# Seules les variables qui comptent pour le modèle du volet 1 sont posées (voir docs/audit-interface.md).
# Chaque mot correspond à une valeur numérique, choisie au milieu de son groupe dans le jeu d'entraînement
# (4 groupes de même taille ; 5 pour les 3 variables les plus importantes). Les valeurs respectent
# les bornes de validation de main.py.
ETAPES_INTERFACE = [
    ("Vie", [
        ("stress_level", "Niveau de stress",
         [("Très faible", 2), ("Faible", 4), ("Moyen", 5), ("Élevé", 6), ("Très élevé", 8)]),
        ("motivation_score", "Motivation",
         [("Très basse", 1), ("Basse", 3), ("Moyenne", 4), ("Bonne", 6), ("Très bonne", 8)]),
        ("daily_study_hours", "Temps d'étude par jour",
         [("Presque pas", 0.4), ("Peu", 2.0), ("Correct", 3.2), ("Beaucoup", 4.9)]),
        ("self_learning_hours_per_week", "Autoformation par semaine",
         [("Aucune", 0.0), ("Un peu", 3.4), ("Régulière", 7.7), ("Intense", 13.2)]),
        ("career_clarity_score", "Clarté du projet de carrière",
         [("Très flou", 2), ("Flou", 4), ("Clair", 6), ("Très clair", 8)]),
    ]),
    ("Utilisation de l'IA", [
        ("ai_dependency_score", "Dépendance à l'IA",
         [("Aucune", 1), ("Faible", 3), ("Moyenne", 4), ("Forte", 6), ("Très forte", 8)]),
        ("ai_replaces_own_thinking_score", "L'IA réfléchit à ma place",
         [("Jamais", 1), ("Rarement", 2), ("Souvent", 3), ("Presque toujours", 5)]),
        ("uses_ai_for_assignments", "L'IA pour les travaux",
         [("Jamais", "Never"), ("Rarement", "Rarely"), ("Parfois", "Sometimes"),
          ("Souvent", "Frequently"), ("Toujours", "Always")]),
        ("daily_ai_tool_usage_hrs", "Temps avec l'IA par jour",
         [("Presque pas", 0.0), ("Un peu", 1.1), ("Régulier", 2.5), ("Intensif", 4.1)]),
    ]),
]
VARIABLES_INTERFACE = [variable for _, questions in ETAPES_INTERFACE for variable, _, _ in questions]
MOTS_PAR_VARIABLE = {variable: mots for _, questions in ETAPES_INTERFACE for variable, _, mots in questions}

# Valeur « habituelle » des 26 variables (médiane ou catégorie la plus fréquente du jeu d'entraînement, 60 %).
# Sert pour les variables qui ne sont pas posées à l'écran et que le dossier de l'étudiant ne fournit pas.
VALEURS_PAR_DEFAUT = {
    "age": 21, "year_of_study": 2, "daily_ai_tool_usage_hrs": 1.8, "ai_replaces_own_thinking_score": 3,
    "ai_dependency_score": 4, "placement_anxiety_score": 6, "fear_of_job_loss_to_ai": 4,
    "interview_anxiety_score": 6, "career_clarity_score": 5, "resume_confidence_score": 3,
    "internship_experience": 2, "weekly_job_application_count": 10, "skill_development_courses_taken": 2,
    "daily_study_hours": 2.6, "self_learning_hours_per_week": 5.5, "social_media_hrs_per_day": 3.0,
    "sleep_hours": 7.0, "stress_level": 5, "motivation_score": 4,
    "college_tier": "Tier 3", "uses_ai_for_assignments": "Never", "gender": "Male",
    "degree_type": "B.Tech/B.E.", "stream": "CS/IT", "urban_or_rural": "Urban",
    "primary_ai_tools_used": "ChatGPT",
}


def mot_le_plus_proche(variable: str, valeur) -> str:
    """Le mot de l'échelle qui correspond le mieux à une valeur (utile pour afficher le dossier d'un étudiant)."""
    mots = MOTS_PAR_VARIABLE[variable]
    if isinstance(mots[0][1], str):
        return next((mot for mot, valeur_mot in mots if valeur_mot == valeur), mots[0][0])
    return min(mots, key=lambda paire: abs(paire[1] - valeur))[0]
