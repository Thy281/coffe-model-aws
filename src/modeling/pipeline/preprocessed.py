# %%

from pathlib import Path
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import pandas as pd

from src.modeling.pipeline.pipeline import get_features

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = PROJECT_ROOT / "data" / "gold" / "ABT.parquet"

def load_gold():
    return pd.read_parquet(INPUT_PATH)

# %%

def create_preprocessed():
    numeric_features, categorical_features = get_features()

    numeric_pipeline = Pipeline([
        ("imputer", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(
            handle_unknown = "ignore"
        ))
    ])

    return ColumnTransformer([
        ('numeric', numeric_pipeline, numeric_features),
        ('categorical', categorical_pipeline, categorical_features)
    ])

# %%

