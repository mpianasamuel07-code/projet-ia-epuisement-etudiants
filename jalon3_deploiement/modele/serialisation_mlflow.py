# modele/serialisation_mlflow.py
# Fonction réutilisable pour SÉRIALISER un pipeline avec MLflow.
# On peut l'appeler depuis le notebook de l'équipe :
#
#     from modele.serialisation_mlflow import sauvegarder_avec_mlflow
#     sauvegarder_avec_mlflow(pipeline=mon_pipeline, nom_experience="Volet1_Epuisement",
#                             nom_modele_registre="volet1_risque_epuisement",
#                             dossier_sortie=CHEMIN_MODELE_VOLET1,
#                             exemple_entree=variables_validation.head(3),
#                             predictions_exemple=pipeline.predict(variables_validation.head(3)),
#                             parametres={...}, metriques={...})

import os
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

DOSSIER_RACINE = Path(__file__).resolve().parent.parent

# cloudpickle = le classique (.pkl). On ne charge que des modèles dont on fait confiance à la source.
FORMAT_SERIALISATION = "cloudpickle"


def choisir_adresse_de_suivi() -> str:
    """Si MLFLOW_TRACKING_URI est défini (ex. DagsHub), on l'utilise. Sinon, base SQLite locale."""
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{DOSSIER_RACINE / 'mlflow.db'}")


def sauvegarder_avec_mlflow(pipeline, nom_experience, nom_modele_registre, dossier_sortie,
                            exemple_entree, predictions_exemple, parametres, metriques,
                            nom_run=None) -> str:
    """Enregistre le pipeline dans un run MLflow (registre inclus) ET dans dossier_sortie.
    Retourne l'identifiant du run."""
    mlflow.set_tracking_uri(choisir_adresse_de_suivi())
    mlflow.set_experiment(nom_experience)

    # Colonnes entières en décimales : évite l'erreur de schéma si une valeur manque à l'inférence
    colonnes_entieres = exemple_entree.select_dtypes(include="integer").columns
    exemple_entree = exemple_entree.astype({colonne: "float64" for colonne in colonnes_entieres})

    # La signature décrit les colonnes attendues et le type de la sortie
    signature_modele = infer_signature(exemple_entree, predictions_exemple)

    with mlflow.start_run(run_name=nom_run) as run_mlflow:
        mlflow.log_params(parametres)
        mlflow.log_metrics(metriques)

        # 1) Dans le run MLflow + Model Registry
        mlflow.sklearn.log_model(
            sk_model=pipeline, name="modele", signature=signature_modele,
            input_example=exemple_entree, registered_model_name=nom_modele_registre,
            serialization_format=FORMAT_SERIALISATION,
        )

        # 2) Copie autonome dans le dépôt : c'est elle que l'API et Docker utilisent
        dossier_sortie = Path(dossier_sortie)
        if dossier_sortie.exists():
            shutil.rmtree(dossier_sortie)
        mlflow.sklearn.save_model(
            sk_model=pipeline, path=str(dossier_sortie), signature=signature_modele,
            input_example=exemple_entree, serialization_format=FORMAT_SERIALISATION,
        )
        return run_mlflow.info.run_id
