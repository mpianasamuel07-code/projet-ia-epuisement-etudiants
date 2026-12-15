# modele/generer_donnees_demo.py
# Génère un FAUX jeu de données avec les mêmes colonnes et les mêmes valeurs possibles que le vrai (Kaggle).
# Sert seulement à tester la chaîne de déploiement tant que le vrai CSV n'est pas dans modele/data/.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configuration import CATEGORIES_ORDINALES, CHEMIN_DONNEES_PAR_DEFAUT, VALEURS_NOMINALES


def generer_donnees_demo(nombre_etudiants: int = 6000, graine: int = 42) -> pd.DataFrame:
    generateur = np.random.default_rng(graine)
    taille = nombre_etudiants
    entier = lambda minimum, maximum: generateur.integers(minimum, maximum + 1, taille)

    tableau = pd.DataFrame({
        "student_id": [f"STU_{numero + 1:05d}" for numero in range(taille)],
        "age": entier(18, 28),
        "gender": generateur.choice(VALEURS_NOMINALES["gender"], taille, p=[0.5, 0.47, 0.03]),
        "degree_type": generateur.choice(VALEURS_NOMINALES["degree_type"], taille),
        "stream": generateur.choice(VALEURS_NOMINALES["stream"], taille),
        "year_of_study": entier(1, 4),
        "college_tier": generateur.choice(CATEGORIES_ORDINALES["college_tier"], taille),
        "urban_or_rural": generateur.choice(VALEURS_NOMINALES["urban_or_rural"], taille),
        "daily_ai_tool_usage_hrs": generateur.uniform(0, 8, taille).round(1),
        "primary_ai_tools_used": generateur.choice(
            VALEURS_NOMINALES["primary_ai_tools_used"][:-1] + [None], taille),
        "uses_ai_for_assignments": generateur.choice(CATEGORIES_ORDINALES["uses_ai_for_assignments"], taille),
        "ai_replaces_own_thinking_score": entier(1, 5),
        "ai_dependency_score": entier(1, 10),
        "placement_anxiety_score": entier(1, 10),
        "fear_of_job_loss_to_ai": entier(1, 5),
        "career_clarity_score": entier(1, 10),
        "internship_experience": entier(0, 4),
        "weekly_job_application_count": entier(0, 35),
        "resume_confidence_score": entier(1, 5),
        "interview_anxiety_score": entier(1, 10),
        "daily_study_hours": generateur.uniform(0, 10.3, taille).round(1),
        "self_learning_hours_per_week": generateur.uniform(0, 31, taille).round(1),
        "skill_development_courses_taken": entier(0, 10),
        "social_media_hrs_per_day": generateur.uniform(0, 8, taille).round(1),
        "sleep_hours": generateur.uniform(4, 10, taille).round(1),
        "stress_level": entier(1, 10),
        "motivation_score": entier(1, 10),
        "overall_career_readiness_score": generateur.uniform(1, 10, taille).round(2),
    })
    score_brut = (0.55 * tableau["stress_level"] - 0.45 * tableau["motivation_score"]
                  + 0.20 * tableau["ai_dependency_score"] + 0.10 * tableau["placement_anxiety_score"]
                  + 4 + generateur.normal(0, 1.2, taille))
    tableau["burnout_score"] = score_brut.clip(1, 10).round().astype(int)
    probabilite_consulter = 0.08 + 0.05 * (tableau["burnout_score"] - 1)
    tableau["seeks_career_counseling"] = (generateur.random(taille) < probabilite_consulter).astype(float)

    # Quelques valeurs manquantes, comme dans le vrai jeu
    for colonne in ["self_learning_hours_per_week", "social_media_hrs_per_day", "sleep_hours", "seeks_career_counseling"]:
        tableau.loc[generateur.random(taille) < 0.015, colonne] = np.nan
    return tableau


if __name__ == "__main__":
    CHEMIN_DONNEES_PAR_DEFAUT.parent.mkdir(parents=True, exist_ok=True)
    donnees_demo = generer_donnees_demo()
    donnees_demo.to_csv(CHEMIN_DONNEES_PAR_DEFAUT, index=False)
    print(f"Données de démo écrites dans {CHEMIN_DONNEES_PAR_DEFAUT} ({len(donnees_demo)} lignes)")
