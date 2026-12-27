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

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV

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
                "model__n_estimators": [100, 300, 500],
                "model__max_depth": [10, 20, 30],
                "model__min_samples_leaf": [1, 3, 5],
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
                "model__n_estimators": [100, 200, 300, 400, 500],
                "model__max_depth": [3, 6, 10,],
                "model__learning_rate": [0.05, 0.1, 0.15],
            },
        },

        "Ridge": {
            "model": Ridge(solver="lsqr"),
            "params": {
                "model__alpha": [0.1, 1.0, 10.0, 100.0],
            },
        },

        "Dummy": {
            "model": DummyRegressor(
                strategy="median"
            ),
            "params_grid": {},
        }
    }

# %%

scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

def create_grid_search(model, params, cv=5, n_jobs=-1):
    pipeline = create_pipeline(model)

    return GridSearchCV(
        estimator=pipeline,
        param_grid=params,
        scoring=scoring,
        cv=cv,
        refit="mae",
        n_jobs=n_jobs
    )

def run_optuna(
    model, params, X_train, y_train,
    n_trials=20, cv=5, n_jobs=2, timeout=None,
):
    if n_trials < 1:
        raise ValueError("n_trials deve ser maior que zero.")
    if not 2 <= cv <= len(X_train):
        raise ValueError("cv deve estar entre 2 e o número de registros de treino.")
    if not params or any(len(values) == 0 for values in params.values()):
        raise ValueError("Informe opções para todos os hiperparâmetros.")

    def objective(trial):
        selected_params = {
            name: trial.suggest_categorical(name, values)
            for name, values in params.items()
        }
        pipeline = create_pipeline(clone(model))
        pipeline.set_params(**selected_params)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            error_score="raise",
        )

        metrics = {
            "mae": float(-scores["test_mae"].mean()),
            "rmse": float(-scores["test_rmse"].mean()),
            "r2": float(scores["test_r2"].mean()),
        }

        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("A validação retornou métricas não finitas.")
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        return metrics["mae"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=1)

    best_pipeline = create_pipeline(clone(model))
    best_pipeline.set_params(**study.best_params)
    best_pipeline.fit(X_train, y_train)
    return study, best_pipeline

if __name__ == "__main__":
    main()

# %%
