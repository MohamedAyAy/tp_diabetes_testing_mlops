import os
import sys
import time

import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Any, Dict, Optional, Tuple

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models.signature import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from config import MLFLOW_EXPERIMENT, MODEL_NAME, MODELS_DIR, RANDOM_STATE
from src.data_loader import (build_preprocessor, load_diabetes_dataset,
                             preprocess_data)
from src.evaluate import compute_metrics, plot_confusion_matrix


def train_and_track(
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    class_weight: Optional[str] = None,
    run_name: str = "RF_run",
) -> Tuple[Pipeline, Dict[str, float], str]:
    """Entraîne un modèle RandomForest et trace l'expérience avec MLflow.

    Args:
        n_estimators (int, optional): Le nombre d'arbres dans la forêt. Defaults to 100.
        max_depth (Optional[int], optional): La profondeur maximale des arbres. Defaults to None.
        min_samples_split (int, optional): Le nombre minimum d'échantillons requis pour diviser un noeud interne. Defaults to 2.
        min_samples_leaf (int, optional): Le nombre minimum d'échantillons requis pour être à un noeud feuille. Defaults to 1.
        class_weight (Optional[str], optional): Poids associés aux classes. "balanced" ou None. Defaults to None.
        run_name (str, optional): Le nom du run pour MLflow. Defaults to 'RF_run'.

    Returns:
        Tuple[Pipeline, Dict[str, float], str]: Un tuple contenant le pipeline entraîné, les métriques sur le jeu de test, et le run_id MLflow.
    """
    # 1. Configuration MLflow
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        # 2. Chargement et preprocessing
        df = load_diabetes_dataset()
        X_train, X_test, y_train, y_test, feature_names = preprocess_data(df)
        preprocessor = build_preprocessor(feature_names)
        # 3. Enregistrement des PARAMETRES
        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth if max_depth else "unlimited",
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
                "class_weight": str(class_weight),
                "random_state": RANDOM_STATE,
                "test_size": 0.2,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "n_features": len(feature_names),
            }
        )
        # 4. Construction et entrainement du pipeline
        pipeline = Pipeline(
            [
                ("preprocessing", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_split=min_samples_split,
                        min_samples_leaf=min_samples_leaf,
                        class_weight=class_weight,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        start_time = time.time()
        pipeline.fit(X_train, y_train)
        training_time = time.time() - start_time

        # 5. Enregistrement des METRIQUES (train ET test)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_pred, y_proba)

        y_train_pred = pipeline.predict(X_train)
        y_train_proba = pipeline.predict_proba(X_train)[:, 1]
        train_metrics = compute_metrics(y_train, y_train_pred, y_train_proba)

        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metric("training_time_seconds", round(training_time, 3))
        # 6. Tags de contexte
        mlflow.set_tags(
            {
                "algorithm": "RandomForestClassifier",
                "dataset": "Pima Indians Diabetes",
                "task": "binary_classification",
                "framework": "scikit-learn",
            }
        )
        # 7. Enregistrement du MODELE avec signature
        input_example = pd.DataFrame(X_test[:3], columns=feature_names)
        output_example = pd.DataFrame(y_pred[:3], columns=["Outcome"])
        signature = infer_signature(input_example, output_example)
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=MODEL_NAME
            # -> Model Registry
        )
        # 8. Artefacts visuels — matrice de confusion
        cm_path = plot_confusion_matrix(y_test, y_pred, run_name, MODELS_DIR)
        mlflow.log_artifact(cm_path, artifact_path="plots")
        # 9. Rapport texte
        from sklearn.metrics import classification_report

        report = classification_report(y_test, y_pred)
        report_path = os.path.join(MODELS_DIR, f"report_{run_name}.txt")
        with open(report_path, "w") as f:
            f.write(f"Run: {run_name}\n\n" + report)
        mlflow.log_artifact(report_path, artifact_path="reports")
        print(f'Run "{run_name}" termine | ID: {run.info.run_id[:8]}...')
        print(f'test_roc_auc={test_metrics["roc_auc"]:.4f}')
        print(f'train_roc_auc={train_metrics["roc_auc"]:.4f}')
        return pipeline, test_metrics, run.info.run_id


if __name__ == "__main__":
    train_and_track(n_estimators=100, max_depth=None, run_name="RF_baseline")
