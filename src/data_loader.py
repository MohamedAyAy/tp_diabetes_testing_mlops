import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_STATE, RAW_DIR, TARGET_COLUMN, TEST_SIZE


def load_diabetes_dataset() -> pd.DataFrame:
    """Charge le dataset Pima Indians Diabetes depuis OpenML.

    Returns:
        pd.DataFrame: Un DataFrame contenant les features et la colonne cible 'Outcome'.
    """
    print("Chargement du dataset Pima Indians Diabetes...")
    dataset = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = dataset.frame.copy()
    # La cible est 'tested_positive'/'tested_negative' -> convertir en 0/1
    df["Outcome"] = (df["class"] == "tested_positive").astype(int)
    df = df.drop(columns=["class"])
    print(f"Dataset charge : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print(f'Distribution : {df["Outcome"].value_counts().to_dict()}')
    return df


def preprocess_data(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Prépare les données pour l'entraînement.

    Remplace les zéros aberrants (médicalement impossibles) par la médiane et
    réalise le split train/test de façon stratifiée.

    Args:
        df (pd.DataFrame): Le DataFrame brut contenant les données Pima Indians Diabetes.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]: Un tuple contenant:
            - X_train: Features d'entraînement
            - X_test: Features de test
            - y_train: Labels d'entraînement
            - y_test: Labels de test
            - feature_names: Liste des noms des features
    """
    # Colonnes ou 0 est medicalement impossible
    zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(df[col].median())
    feature_names = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_names].values
    y = df[TARGET_COLUMN].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )  # important : preserve le ratio 65/35
    print(f"Train : {len(X_train)} | Test : {len(X_test)}")
    return X_train, X_test, y_train, y_test, feature_names


def build_preprocessor(feature_names: list) -> ColumnTransformer:
    """Cree un preprocessor sklearn avec StandardScaler sur toutes les features."""
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    return ColumnTransformer(
        transformers=[("num", numeric_transformer, list(range(len(feature_names))))]
    )
