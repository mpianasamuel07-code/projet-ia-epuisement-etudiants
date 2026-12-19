# Audit de l'interface et des modèles

Faits mesurés le 13 décembre 2026 sur le dépôt `oeudiredoli-dev/api-risque-epuisement` (branche `main`, commit `6fd4071`). Rien n'a été réentraîné.

## 1. Seuils utilisés dans le code

| Où | Seuil | Rôle |
|---|---|---|
| `configuration.py` : `convertir_score_en_niveau` | score d'épuisement ≤ 4 → Faible, 5 à 6 → Moyen, ≥ 7 → Élevé | Cible du volet 1 |
| `configuration.py` : `SEUIL_DECISION_SOUTIEN` | 0,50 | Volet 2 : « consultera un conseiller » oui/non |
| `main.py` : `POIDS_INDICE_RISQUE` | 0 / 0,5 / 1 | Indice de risque 0 à 100 (moyenne pondérée des probabilités) |

Aucun seuil de 0,70 ou 0,75 n'existe dans le code avant cette branche. Les seuils 0,50 / 0,75 / 0,85 des niveaux d'aide sont une **proposition** ajoutée dans cette branche (`NIVEAUX_AIDE`), à valider.

## 2. Pourquoi l'écran disait « n'a pas besoin d'aide » avec 90 % de risque

`pages/index.html` (lignes 306 à 310) affiche le résultat du **volet 2** : « Consultera probablement un conseiller : OUI / NON ». Ce volet estime si l'étudiant ira *de lui-même* voir un conseiller (seuil 0,50). Ce n'est pas le niveau de risque d'épuisement du volet 1. Un étudiant peut avoir un risque très élevé et une faible probabilité de consulter : l'écran affichait alors « NON », ce qui se lisait « pas besoin d'aide ».
Correction : la nouvelle interface (`/interface`) ne montre que le niveau d'aide, calculé avec la probabilité « Élevé » du volet 1.

## 3. Les modèles sont-ils des modèles de démonstration ?

**Non.** Le README disait « données de démonstration », mais en relançant les modèles sauvegardés sur le jeu de validation du CSV Kaggle synthétique (`modele/data/donnees_etudiants.csv`, 15 000 lignes, même découpage 60/20/20 et même graine 42 que `entrainer_modeles.py`) :

| Volet | Mesure | Résultat |
|---|---|---|
| 1 | F1 macro | 0,640 (exactitude 0,634) |
| 2 | F1 « oui » (seuil 0,50) | 0,597 (rappel 0,728) |

Ces chiffres sont identiques à ceux rapportés lors des séances précédentes. Le README a été corrigé.

Autres écarts constatés (non modifiés) :
- `convertir_score_en_niveau` met Faible = 1 à 4 (32,2 % des étudiants), Moyen = 5 à 6 (36,4 %), Élevé = 7 à 10 (31,4 %). Les notes de la phase d'exploration parlaient de Faible = 1 à 3 et Moyen = 4 à 6. **À confirmer avec le notebook de référence du Jalon 2.** Cela change la cible, donc il ne faut pas modifier sans accord de l'équipe.
- Le script d'entraînement applique `StandardScaler` aux deux variables ordinales (le README l'avait déjà signalé).
- Le README annonçait 11 tests ; `test/test_api.py` en compte 18. Avec `test/test_interface.py` : 40.
- `python -m pytest test -v` plantait à la collecte (trois scripts dans `test/`). Corrigé avec `test/conftest.py`.
- Les 11 fichiers affichés « modifiés » par git (avant cette branche) ne diffèrent que par les fins de ligne (Windows CRLF). Le contenu est identique.

## 4. Quelles variables comptent (volet 1)

Importance par permutation sur le jeu de validation (baisse du F1 macro quand on mélange la variable), modèle sauvegardé :

| Variable | Baisse du F1 macro |
|---|---|
| stress_level | 0,163 |
| motivation_score | 0,139 |
| ai_dependency_score | 0,055 |
| ai_replaces_own_thinking_score | 0,005 |
| uses_ai_for_assignments | 0,003 |
| self_learning_hours_per_week, daily_study_hours | 0,002 |
| age, skill_development_courses_taken, career_clarity_score | 0,002 |
| 16 autres variables | de 0,0014 à -0,002 (aucun apport mesurable) |

Trois variables font presque tout le travail. Le sommeil, l'usage du téléphone et les anxiétés n'ont pas d'effet mesurable sur ce modèle. Le jeu de données ne contient pas d'activité physique.

## 5. Variables gardées à l'écran (9) et perte de précision

Les 9 variables : stress, motivation, temps d'étude par jour, autoformation par semaine, clarté du projet de carrière (étape « Vie ») ; dépendance à l'IA, l'IA réfléchit à ma place, l'IA pour les travaux, temps avec l'IA par jour (étape « Utilisation de l'IA »). Les 17 autres variables du modèle sont remplies avec le dossier de l'étudiant, ou la valeur habituelle (médiane / catégorie la plus fréquente de l'entraînement).

F1 macro sur le jeu de validation (script `modele/mesurer_interface.py`) :

| Cas | F1 macro |
|---|---|
| 26 variables, valeurs exactes | 0,640 |
| 9 variables affichées, valeurs exactes | 0,643 |
| 9 variables affichées, réponses en mots (arrondies au mot le plus proche) | 0,633 |

On perd donc environ 0,007 de F1 macro avec les réponses en mots. Aucune variable n'est retirée du modèle.

## 6. Échelles en mots

Valeurs choisies au milieu de chaque groupe d'entraînement (5 mots pour stress, motivation et dépendance à l'IA ; 4 mots pour les autres). Voir `ETAPES_INTERFACE` dans `configuration.py`. `test/test_interface.py` vérifie que chaque mot donne une valeur acceptée par la validation Pydantic et par l'API, que les valeurs croissent avec les mots, et que plus de stress donne plus de risque.
