# Risque d'épuisement chez les étudiants – Équipe 6

Projet universitaire d'IA (cours « Projet IA : Méthodologie et déploiement », Collège La Cité).

> **Estimation, pas un diagnostic.** Ce projet estime un niveau de risque à partir de données **synthétiques**. Il ne remplace ni un professionnel de la santé, ni un conseiller, et ne décrit aucun vrai étudiant.

## But

Repérer tôt les étudiants à risque d'épuisement (burnout) afin d'orienter le soutien. Le projet porte **uniquement sur les étudiants**.

## Données

- Jeu Kaggle **synthétique** de 15 000 étudiants, publié sous licence MIT : [AI Depndency, Career Anxiety and Student Burnout](https://www.kaggle.com/datasets/sridipbasu/ai-depndency-career-anxiety-and-student-burnout) (auteur : sridipbasu). Copie dans le dépôt : `ai_dependency_career_anxiety_students.csv`. Aucune donnée réelle.
- `feature_dictionary.csv` : dictionnaire des variables.
- Les noms d'étudiants du tableau de bord sont **fictifs** (le jeu n'en contient pas).

## Les deux volets

| Volet | Question | Résultat |
|---|---|---|
| 1 – Risque d'épuisement | Quel est le niveau d'épuisement de l'étudiant ? | Faible (score 1–4), Moyen (5–6) ou Élevé (7–10), avec les probabilités et les facteurs qui expliquent le résultat |
| 2 – Soutien | L'étudiant ira-t-il voir un conseiller d'orientation de carrière ? | Oui / non, avec la probabilité (seuil 0,50) |

Les deux volets utilisent une **régression logistique** (scikit-learn 1.9.1). Les modèles sont sérialisés avec MLflow dans `jalon3_deploiement/modeles_serialises/`. Au Jalon 2, les cibles ne sont pas toutes atteintes : le détail est dans la page de démonstration de l'API.

## Structure du dépôt

```text
.
├── ai_dependency_career_anxiety_students.csv   # jeu synthétique (15 000 étudiants)
├── feature_dictionary.csv                      # dictionnaire des variables
├── burnout_eda_preparation_modelisation_.ipynb # exploration, préparation et modélisation
├── resultats_experiences.csv                   # tableau de suivi des expériences
├── livrables/                                  # cahier de charges et journal (version Jalon 2)
└── jalon3_deploiement/                         # API Flask, pages web, modèles, tests, Dockerfile
    └── README.md                               # détails techniques de l'API
```

## Installation et lancement (Python 3.13)

```bash
cd jalon3_deploiement
py -3.13 -m venv .venv              # Windows ; ailleurs : python3.13 -m venv .venv
source .venv/Scripts/activate       # Git Bash ; Linux/macOS : source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

- Démonstration : http://127.0.0.1:8000
- Tableau de bord : http://127.0.0.1:8000/tableau-de-bord
- Tests (18) : `python -m pip install -r test/requirements.txt`, puis `python -m pytest test --ignore=test/test_request.py -v`
- Docker : voir `jalon3_deploiement/README.md`.

## Limites

- Données synthétiques : les résultats ne se généralisent pas automatiquement à de vrais étudiants.
- Le volet 2 a été entraîné avec le score d'épuisement observé. Pour un nouvel étudiant, l'API l'estime avec le volet 1 : les résultats sont alors plus optimistes qu'en situation réelle.
- La règle du type de soutien suggéré est provisoire.

## Équipe

- Samuel-William Mpiana : propriétaire du dépôt.
- Olleisk Doli : API Flask et tableau de bord.

## Livrables

- [Cahier de charges](livrables/Cahier_de_charges_Equipe6_Jalon2.docx) (version remise au Jalon 2)
- [Journal de projet](livrables/Journal_de_projet_Equipe6_Jalon2.docx) (version remise au Jalon 2)
