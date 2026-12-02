# =============================================================================
# CELLULES À AJOUTER AU NOTEBOOK (après la section 7.7, avant la conclusion)
# Chaque bloc "# %%" = une cellule de code. Les titres "## ..." = cellules texte.
# Elles réutilisent ce qui existe déjà : SEED, build_preprocessor, get_models,
# log_run, resultats, TAGS_BASE, EXP_V1, EXP_V2, LOG_MLFLOW, num_cols_1/2,
# X1_*, y1_*, X2_*, y2_*.
# Avant de commencer, dans Colab : !pip install -q optuna
# =============================================================================


# %% ## 8. Optimisation (tout se fait sur l'ENTRAÎNEMENT ; le test reste fermé)
# --- 8.0 Outils communs ------------------------------------------------------
import os
import joblib
from scipy.stats import loguniform, randint
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     cross_val_predict, GridSearchCV, RandomizedSearchCV)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # 5 plis, stratifiés
SCORING = {1: "f1_macro", 2: "f1"}      # volet 1 : F1 macro ; volet 2 : F1 de la classe « oui » (1)
N_ITER_RANDOM = 30                      # essais de RandomizedSearchCV
N_TRIALS_OPTUNA = 30                    # essais maximum d'Optuna (la règle d'arrêt peut couper avant)
TAGS_OPTIM = {**TAGS_BASE, "etape": "optimisation (validation croisee 5 plis sur train)"}

DONNEES = {
    1: dict(nom="1-épuisement", exp=EXP_V1, cw=None, num=num_cols_1,
            Xtr=X1_train, ytr=y1_train, Xva=X1_val, yva=y1_val),
    2: dict(nom="2-soutien", exp=EXP_V2, cw="balanced", num=num_cols_2,
            Xtr=X2_train, ytr=y2_train, Xva=X2_val, yva=y2_val),
}
MODELES_OPTIM = ["Régression logistique", "Gradient boosting"]   # Random Forest écarté (contrat)

CV_RESULTATS = {}    # (volet, modèle, méthode) -> (moyenne CV, écart-type CV)
MEILLEURS = {}       # (volet, modèle) -> dict(cv, std, chaine, methode, params)
HISTORIQUE = {}      # (volet, modèle) -> liste des scores CV, dans l'ordre des essais


def chaine(num_cols, modele):
    return Pipeline([("preparation", build_preprocessor(num_cols)), ("modele", modele)])


def metriques_val(volet, y_vrai, y_pred):
    """Les métriques du contrat, calculées sur n'importe quel jeu (validation ou test)."""
    m = {"accuracy": accuracy_score(y_vrai, y_pred)}
    if volet == 1:
        prec = precision_score(y_vrai, y_pred, labels=[2], average="macro")
        m.update(f1_macro=f1_score(y_vrai, y_pred, average="macro"),
                 rappel_eleve=recall_score(y_vrai, y_pred, labels=[2], average="macro"),
                 precision_eleve=prec, fausses_alertes_eleve=1 - prec)
    else:
        m.update(f1_oui=f1_score(y_vrai, y_pred, pos_label=1),
                 rappel_oui=recall_score(y_vrai, y_pred, pos_label=1),
                 precision_oui=precision_score(y_vrai, y_pred, pos_label=1))
    return m


def noter(volet, configuration, nom_modele, metriques, params=None, modele=None):
    """Un essai = une ligne dans resultats_experiences.csv + un run MLflow."""
    d = DONNEES[volet]
    resultats.append({"volet": d["nom"], "configuration": configuration,
                      "modèle": nom_modele, **metriques})
    pd.DataFrame(resultats).round(4).to_csv("resultats_experiences.csv", index=False)
    if LOG_MLFLOW:
        propres = {k: float(v) for k, v in metriques.items() if v is not None and not np.isnan(v)}
        log_run(d["exp"], f"{nom_modele} | {configuration}",
                params={"volet": d["nom"], "modele": nom_modele, "configuration": configuration,
                        "seed": SEED, "cv": "5 plis stratifies", **(params or {})},
                metrics=propres, tags={**TAGS_OPTIM, "volet": d["nom"]}, modele=modele)


def regle_arret(scores, seuil=0.005, n=3):
    """Règle du contrat : True si les n derniers essais gagnent chacun moins de 0,5 point
    (0,005) par rapport au meilleur score obtenu avant eux."""
    meilleur, gains = None, []
    for s in scores:
        gains.append(np.inf if meilleur is None else max(0.0, s - meilleur))
        meilleur = s if meilleur is None else max(meilleur, s)
    return len(gains) >= n and all(g < seuil for g in gains[-n:])


def enregistrer_essai(volet, nom_modele, methode, pipeline, cv_moy, cv_std, params):
    """Évalue sur la VALIDATION le modèle réglé (déjà ajusté sur le train), puis le consigne."""
    d = DONNEES[volet]
    m = metriques_val(volet, d["yva"], pipeline.predict(d["Xva"]))
    m.update(cv_moyenne=cv_moy, cv_ecart_type=cv_std)
    noter(volet, methode, nom_modele, m,
          params={f"hp_{k}": v for k, v in params.items()}, modele=pipeline)
    CV_RESULTATS[(volet, nom_modele, methode)] = (cv_moy, cv_std)
    HISTORIQUE.setdefault((volet, nom_modele), []).append(cv_moy)
    cle = (volet, nom_modele)
    if cle not in MEILLEURS or cv_moy > MEILLEURS[cle]["cv"]:
        MEILLEURS[cle] = dict(cv=cv_moy, std=cv_std, chaine=pipeline, methode=methode, params=params)
    return m


# %% ## 8.1 Validation croisée à 5 plis, réglages par défaut (point de départ)
for volet in (1, 2):
    d = DONNEES[volet]
    for nom_modele in MODELES_OPTIM:
        modele = get_models(d["cw"])[nom_modele]
        pipe = chaine(d["num"], modele)
        scores = cross_val_score(pipe, d["Xtr"], d["ytr"], cv=CV, scoring=SCORING[volet], n_jobs=-1)
        pipe.fit(d["Xtr"], d["ytr"])
        enregistrer_essai(volet, nom_modele, "CV5 réglages par défaut", pipe,
                          scores.mean(), scores.std(), {})
        print(f"Volet {volet} | {nom_modele:22s} | {SCORING[volet]} CV5 = "
              f"{scores.mean():.3f} ± {scores.std():.3f}   (plis : {np.round(scores, 3)})")


# %% ## 8.2 GridSearchCV et RandomizedSearchCV
ESPACE_GRID = {
    "Régression logistique": {"modele__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "Gradient boosting": {"modele__learning_rate": [0.03, 0.06, 0.1],
                          "modele__max_leaf_nodes": [8, 15, 31],
                          "modele__l2_regularization": [0.0, 1.0]},
}
ESPACE_RANDOM = {
    "Régression logistique": {"modele__C": loguniform(1e-3, 1e2)},
    "Gradient boosting": {"modele__learning_rate": loguniform(0.01, 0.3),
                          "modele__max_iter": randint(100, 500),
                          "modele__max_leaf_nodes": randint(8, 48),
                          "modele__min_samples_leaf": randint(10, 100),
                          "modele__l2_regularization": loguniform(1e-3, 10)},
}

for volet in (1, 2):
    d = DONNEES[volet]
    for nom_modele in MODELES_OPTIM:
        base = chaine(d["num"], get_models(d["cw"])[nom_modele])
        recherches = {
            "GridSearchCV": GridSearchCV(base, ESPACE_GRID[nom_modele], scoring=SCORING[volet],
                                         cv=CV, n_jobs=-1),
            "RandomizedSearchCV": RandomizedSearchCV(base, ESPACE_RANDOM[nom_modele],
                                                     n_iter=N_ITER_RANDOM, scoring=SCORING[volet],
                                                     cv=CV, n_jobs=-1, random_state=SEED),
        }
        for methode, recherche in recherches.items():
            recherche.fit(d["Xtr"], d["ytr"])           # l'entraînement seulement ; refit = True
            i = recherche.best_index_
            enregistrer_essai(volet, nom_modele, methode, recherche.best_estimator_,
                              recherche.cv_results_["mean_test_score"][i],
                              recherche.cv_results_["std_test_score"][i],
                              {k.replace("modele__", ""): v for k, v in recherche.best_params_.items()})
            print(f"Volet {volet} | {nom_modele:22s} | {methode:19s} | CV5 = "
                  f"{recherche.best_score_:.3f} | {recherche.best_params_}")


# %% ## 8.3 Optuna (s'arrête tout seul selon la règle du contrat)
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)


def modele_optuna(nom_modele, p, cw):
    if nom_modele == "Régression logistique":
        return LogisticRegression(max_iter=1000, class_weight=cw, **p)
    return HistGradientBoostingClassifier(class_weight=cw, random_state=SEED, **p)


def proposer(trial, nom_modele):
    if nom_modele == "Régression logistique":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 500),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 48),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10, log=True)}


def arreter_si_plateau(etude, essai):
    """Règle du contrat appliquée aux essais d'Optuna."""
    valeurs = [t.value for t in etude.trials if t.value is not None]
    if regle_arret(valeurs):
        etude.stop()


for volet in (1, 2):
    d = DONNEES[volet]
    for nom_modele in MODELES_OPTIM:
        def objectif(trial, d=d, nom_modele=nom_modele, volet=volet):
            p = proposer(trial, nom_modele)
            pipe = chaine(d["num"], modele_optuna(nom_modele, p, d["cw"]))
            return cross_val_score(pipe, d["Xtr"], d["ytr"], cv=CV,
                                   scoring=SCORING[volet], n_jobs=-1).mean()

        etude = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        etude.optimize(objectif, n_trials=N_TRIALS_OPTUNA, callbacks=[arreter_si_plateau])
        etude.trials_dataframe().to_csv(f"optuna_volet{volet}_{nom_modele.replace(' ', '_')}.csv",
                                        index=False)        # tous les essais d'Optuna, conservés

        p = etude.best_params
        pipe = chaine(d["num"], modele_optuna(nom_modele, p, d["cw"]))
        scores = cross_val_score(pipe, d["Xtr"], d["ytr"], cv=CV, scoring=SCORING[volet], n_jobs=-1)
        pipe.fit(d["Xtr"], d["ytr"])
        enregistrer_essai(volet, nom_modele, "Optuna", pipe, scores.mean(), scores.std(), p)
        print(f"Volet {volet} | {nom_modele:22s} | Optuna ({len(etude.trials)} essais) | "
              f"CV5 = {scores.mean():.3f} ± {scores.std():.3f} | {p}")


# %% ## 8.4 Bilan de l'optimisation : avant / après, règle d'arrêt, règle du gradient boosting
tab = pd.DataFrame(resultats)
tab = tab[tab["configuration"].isin(["CV5 réglages par défaut", "GridSearchCV",
                                     "RandomizedSearchCV", "Optuna"])]
colonnes = [c for c in ["volet", "modèle", "configuration", "cv_moyenne", "cv_ecart_type",
                        "accuracy", "f1_macro", "rappel_eleve", "fausses_alertes_eleve",
                        "f1_oui", "rappel_oui", "precision_oui"] if c in tab.columns]
print(tab[colonnes].round(3).to_string(index=False))

print("\n--- Règle d'arrêt (3 essais de suite sous 0,5 point de gain) ---")
for (volet, nom_modele), scores in HISTORIQUE.items():
    print(f"Volet {volet} | {nom_modele:22s} | scores CV dans l'ordre : {np.round(scores, 3)} "
          f"-> arrêt déclenché : {regle_arret(scores)}")

print("\n--- Règle du contrat : gradient boosting accepté seulement si gain de F1 macro > 1 point ---")
for volet in (1, 2):
    lr, gb = MEILLEURS[(volet, "Régression logistique")], MEILLEURS[(volet, "Gradient boosting")]
    gain = gb["cv"] - lr["cv"]
    print(f"Volet {volet} : gain GB - LR (CV5) = {gain:+.3f} ; écart-type LR = {lr['std']:.3f} ; "
          f"> 0,010 : {gain > 0.010} ; > écart-type : {gain > lr['std']}")
# Note : au volet 2, la métrique est le F1 « oui » ; la règle de 1 point est appliquée de la même façon.


# %% ## 8.5 Volet 2 : seuil de décision choisi SANS toucher à la validation ni au test
# Choix du modèle final (À DÉCIDER par l'équipe d'après 8.4 et la règle du gradient boosting) :
CHOIX_1 = "Régression logistique"      # ou "Gradient boosting"
CHOIX_2 = "Régression logistique"      # ou "Gradient boosting"

final_1 = MEILLEURS[(1, CHOIX_1)]["chaine"]
final_2 = MEILLEURS[(2, CHOIX_2)]["chaine"]

# Probabilités « hors pli » sur l'entraînement : chaque étudiant est prédit par un modèle qui ne l'a pas vu
proba_oof = cross_val_predict(clone(final_2), X2_train, y2_train, cv=CV,
                              method="predict_proba", n_jobs=-1)[:, 1]
seuils = np.round(np.arange(0.20, 0.801, 0.01), 2)
f1_par_seuil = [f1_score(y2_train, (proba_oof >= s).astype(int), pos_label=1) for s in seuils]
SEUIL_2 = float(seuils[int(np.argmax(f1_par_seuil))])
print(f"Seuil retenu (maximise le F1 « oui » hors pli sur le train) : {SEUIL_2:.2f} "
      f"(F1 hors pli = {max(f1_par_seuil):.3f} ; à 0,50 : {f1_par_seuil[list(seuils).index(0.5)]:.3f})")

pred_val_2 = (final_2.predict_proba(X2_val)[:, 1] >= SEUIL_2).astype(int)
m_seuil = metriques_val(2, y2_val, pred_val_2)
noter(2, f"seuil {SEUIL_2:.2f} choisi hors pli", CHOIX_2, m_seuil,
      params={"seuil_decision": SEUIL_2}, modele=final_2)
print("Validation avec ce seuil :", {k: round(v, 3) for k, v in m_seuil.items()})


# %% ## 8.6 Équité (sur la VALIDATION, avant de retenir le modèle) : écart de plus de 5 points = à signaler
GROUPES = ["gender", "college_tier", "urban_or_rural"]
ECART_MAX = 0.05


def equite(volet, X, y, y_pred):
    """Métriques par groupe + écart max-min. Signale tout écart > 5 points."""
    y_pred = pd.Series(y_pred, index=X.index)
    lignes = []
    for g in GROUPES:
        sous = []
        for valeur, idx in X.groupby(g).groups.items():
            yv, pv = y.loc[idx], y_pred.loc[idx]
            if volet == 1:
                mets = {"f1_macro": f1_score(yv, pv, average="macro"),
                        "rappel_eleve": recall_score(yv, pv, labels=[2], average="macro")}
            else:
                mets = {"f1_oui": f1_score(yv, pv, pos_label=1),
                        "rappel_oui": recall_score(yv, pv, pos_label=1)}
            sous.append({"variable": g, "groupe": valeur, "n": len(idx), **mets})
        sous = pd.DataFrame(sous)
        for c in [c for c in sous.columns if c not in ("variable", "groupe", "n")]:
            sous[f"écart_{c}"] = sous[c].max() - sous[c].min()
            sous[f"à_signaler_{c}"] = sous[f"écart_{c}"] > ECART_MAX
        lignes.append(sous)
    return pd.concat(lignes, ignore_index=True)


eq1_val = equite(1, X1_val, y1_val, final_1.predict(X1_val))
eq2_val = equite(2, X2_val, y2_val, pred_val_2)
print("VOLET 1 (validation)\n", eq1_val.round(3).to_string(index=False))
print("\nVOLET 2 (validation)\n", eq2_val.round(3).to_string(index=False))
# Attention : un petit groupe (ex. « Non-binary », 424 étudiants au total, environ 85 dans la validation)
# donne des mesures très instables. Lire la colonne n avant de conclure.


# %% ## 9. Sauvegarde des modèles retenus (joblib)
joblib.dump({"pipeline": final_1, "modele": CHOIX_1, "volet": "1-épuisement",
             "colonnes": list(X1_train.columns), "seed": SEED}, "modele_final_volet1.joblib")
joblib.dump({"pipeline": final_2, "modele": CHOIX_2, "volet": "2-soutien", "seuil": SEUIL_2,
             "colonnes": list(X2_train.columns), "seed": SEED}, "modele_final_volet2.joblib")
print("Modèles sauvegardés : modele_final_volet1.joblib, modele_final_volet2.joblib")


# %% ## 10. ÉVALUATION FINALE SUR LE TEST : à exécuter UNE SEULE FOIS
# Garde-fou : un fichier TEST_OUVERT.txt est créé après l'exécution (dans Colab il disparaît si
# la session redémarre : ne relancez pas cette cellule de toute façon).
if os.path.exists("TEST_OUVERT.txt"):
    raise RuntimeError("Le test a déjà été ouvert une fois. Ne pas le rouvrir.")

mod1 = joblib.load("modele_final_volet1.joblib")     # on teste bien le modèle SAUVEGARDÉ
mod2 = joblib.load("modele_final_volet2.joblib")

pred_test_1 = mod1["pipeline"].predict(X1_test)
pred_test_2 = (mod2["pipeline"].predict_proba(X2_test)[:, 1] >= mod2["seuil"]).astype(int)

m_test_1 = metriques_val(1, y1_test, pred_test_1)
m_test_2 = metriques_val(2, y2_test, pred_test_2)
eq1_test = equite(1, X1_test, y1_test, pred_test_1)
eq2_test = equite(2, X2_test, y2_test, pred_test_2)

res_test = pd.DataFrame([
    {"volet": "1-épuisement", "modèle": mod1["modele"], **m_test_1},
    {"volet": "2-soutien", "modèle": mod2["modele"], "seuil": mod2["seuil"], **m_test_2},
])
res_test.round(4).to_csv("resultats_test_final.csv", index=False)
open("TEST_OUVERT.txt", "w").write("Test ouvert une seule fois.\n")

if LOG_MLFLOW:
    tags_test = {**TAGS_BASE, "jeu_evalue": "test", "test_utilise": "oui", "etape": "evaluation finale"}
    log_run("Evaluation_Finale", f"Volet 1 | {mod1['modele']} | test",
            params={"modele": mod1["modele"], "seed": SEED}, metrics=m_test_1,
            tags=tags_test, modele=mod1["pipeline"], artefacts=["modele_final_volet1.joblib"])
    log_run("Evaluation_Finale", f"Volet 2 | {mod2['modele']} | test",
            params={"modele": mod2["modele"], "seuil_decision": mod2["seuil"], "seed": SEED},
            metrics=m_test_2, tags=tags_test, modele=mod2["pipeline"],
            artefacts=["modele_final_volet2.joblib"])

print(res_test.round(3).to_string(index=False))
print("\nCibles du contrat -> volet 1 : F1 macro >= 0,65 | rappel Élevé >= 0,70 | fausses alertes <= 35 %"
      "  ;  volet 2 : F1 « oui » >= 0,62")
print("\nÉquité sur le test, volet 1\n", eq1_test.round(3).to_string(index=False))
print("\nÉquité sur le test, volet 2\n", eq2_test.round(3).to_string(index=False))
