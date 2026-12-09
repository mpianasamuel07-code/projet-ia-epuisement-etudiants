# test/exemples.py
# Deux étudiants d'exemple (profil à faible risque et profil à risque élevé), partagés par les tests.

ETUDIANT_FAIBLE_RISQUE = {
    "age": 22, "gender": "Male", "degree_type": "B.Tech/B.E.", "stream": "CS/IT",
    "year_of_study": 3, "college_tier": "Tier 1", "urban_or_rural": "Urban",
    "daily_ai_tool_usage_hrs": 1.5, "primary_ai_tools_used": "ChatGPT",
    "uses_ai_for_assignments": "Sometimes", "ai_replaces_own_thinking_score": 2,
    "ai_dependency_score": 3, "placement_anxiety_score": 3, "fear_of_job_loss_to_ai": 2,
    "interview_anxiety_score": 3, "career_clarity_score": 8, "resume_confidence_score": 4,
    "internship_experience": 2, "weekly_job_application_count": 10,
    "skill_development_courses_taken": 4, "daily_study_hours": 4.0,
    "self_learning_hours_per_week": 8.0, "social_media_hrs_per_day": 1.5,
    "sleep_hours": 8.0, "stress_level": 2, "motivation_score": 9,
}

ETUDIANT_RISQUE_ELEVE = {
    **ETUDIANT_FAIBLE_RISQUE,
    "daily_ai_tool_usage_hrs": 6.5, "uses_ai_for_assignments": "Always",
    "ai_replaces_own_thinking_score": 5, "ai_dependency_score": 9,
    "placement_anxiety_score": 9, "interview_anxiety_score": 9, "career_clarity_score": 2,
    "resume_confidence_score": 1, "daily_study_hours": 9.0, "social_media_hrs_per_day": 6.0,
    "sleep_hours": 4.5, "stress_level": 10, "motivation_score": 2,
}
