# %%

import sys
from pathlib import Path

CURRENT_PATH = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_ROOT = next(
    path for path in (CURRENT_PATH, *CURRENT_PATH.parents)
    if (path / "src" / "modeling").is_dir()
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import GridSearchCV
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

def main():
    from src.modeling.pipeline.preprocessed import load_gold

    df = load_gold()
    print("Dimensões da gold:", df.shape)

    X_train, X_test, y_train, y_test = run_split(df)

    preprocessor, X_train_processed, X_test_processed = _upload_preprocessed(
        X_train, X_test
    )

    return preprocessor, X_train_processed, X_test_processed, y_train, y_test

# %%

def get_features():
    numeric_features = [
        "Age",
        "Coffee_Intake",
        "Caffeine_mg",
        "BMI",
        "Heart_Rate",
        "Physical_Activity_Hours",
        "Smoking",
        "Alcohol_Consumption",
    ]

    categorical_features = [
        "Gender",
        "Country",
        "Sleep_Quality",
        "Stress_Level",
        "Health_Issues",
        "Occupation",
    ]

    return numeric_features, categorical_features

# %%

def run_split(df):
    from src.modeling.pipeline.split import split_dataset

    X_train, X_test, y_train, y_test = split_dataset(df)

    print("Treino:", X_train.shape, "Teste:", X_test.shape)

    return X_train, X_test, y_train, y_test


def _upload_preprocessed(X_train, X_test):
    from src.modeling.pipeline.preprocessed import create_preprocessed

    preprocessor = create_preprocessed()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Treino pré-processado:", X_train_processed.shape)
    print("Teste pré-processado:", X_test_processed.shape)

    return preprocessor, X_train_processed, X_test_processed

# %%

def create_pipeline(model):
    from src.modeling.pipeline.preprocessed import create_preprocessed

    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessed()),
            ("model", model),
        ]
    )

# %%

def get_models():
    return {
        "RandomForest": {
            "model": RandomForestRegressor(
                random_state=42,
                n_jobs=1,
            ),
            "params": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [10, 20],
                "model__min_samples_leaf": [1, 3],
            },
        },

        "XGBoost": {
            "model": XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=1,
                tree_method="hist",
            ),
            "params": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 6],
                "model__learning_rate": [0.05, 0.1],
            },
        },

        "Ridge": {
            "model": Ridge(solver="lsqr"),
            "params": {
                "model__alpha": [0.1, 1.0, 10.0, 100.0],
            },
        },
    }

# %%

def create_grid_search(model, params):
    pipeline = create_pipeline(model)

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    return GridSearchCV(
        estimator=pipeline,
        param_grid=params,
        scoring=scoring,
        refit="mae",  # Escolhe o melhor modelo, com a esolha do mae
        cv=5,  # Valida cada configuração em 5 divisões do treino. ex: 8000 treino e 2000 test dps divide 8000/5 = 1600 isso vira test e 6400 vira treino
        n_jobs=-1,
    )

if __name__ == "__main__":
    main()

# %%
