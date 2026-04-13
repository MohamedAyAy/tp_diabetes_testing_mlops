import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath("."))


@pytest.fixture(scope="session")
def sample_df():
    """DataFrame minimal simulant le dataset Pima Indians Diabetes."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame(
        {
            "Pregnancies": np.random.randint(0, 10, n),
            "Glucose": np.random.uniform(70, 200, n),
            "BloodPressure": np.random.uniform(40, 120, n),
            "SkinThickness": np.random.uniform(0, 60, n),
            "Insulin": np.random.uniform(0, 300, n),
            "BMI": np.random.uniform(18, 50, n),
            "DiabetesPedigree": np.random.uniform(0.1, 2.5, n),
            "Age": np.random.randint(21, 80, n),
            "Outcome": np.random.randint(0, 2, n),
        }
    )


@pytest.fixture(scope="session")
def df_with_zeros(sample_df):
    """DataFrame avec des zéros aberrants dans les colonnes médicales."""
    df = sample_df.copy()
    df.loc[0:9, "Glucose"] = 0
    df.loc[5:14, "BMI"] = 0
    df.loc[0:4, "BloodPressure"] = 0
    return df


@pytest.fixture(scope="session")
def split_data(sample_df):
    """Données splitées via la fonction officielle du projet."""
    from src.data_loader import preprocess_data

    return preprocess_data(sample_df.copy())
