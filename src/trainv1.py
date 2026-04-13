import os
import sys

import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, RANDOM_STATE
from src.data_loader import (build_preprocessor, load_diabetes_dataset,
                             preprocess_data)
from src.evaluate import compute_metrics, plot_confusion_matrix


def train_random_forest(
    n_estimators: int = 100,
    max_depth=None,
    min_samples_split: int = 2,
    class_weight=None,
    run_name: str = "RF_baseline",
):
    # 1. Chargement des donnees
    df = load_diabetes_dataset()
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(df)
    preprocessor = build_preprocessor(feature_names)
    # 2. Pipeline complet
    pipeline = Pipeline(
        [
            ("preprocessing", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    # 3. Entrainement
    print(f"Entrainement : {run_name}")
    pipeline.fit(X_train, y_train)
    # 4. Evaluation
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_proba)
    print("Resultats :", metrics)
    # 5. Sauvegarde
    model_path = os.path.join(MODELS_DIR, f"{run_name}.pkl")
    joblib.dump(pipeline, model_path)
    print(f"Modele sauvegarde : {model_path}")
    return pipeline, metrics


if __name__ == "__main__":
    train_random_forest(n_estimators=100, max_depth=None, run_name="RF_baseline")
