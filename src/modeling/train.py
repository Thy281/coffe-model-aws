# %%

from pathlib import Path
import sys

CURRENT_PATH = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_ROOT = next(
    path for path in (CURRENT_PATH, *CURRENT_PATH.parents)
    if (path / "src" / "modeling").is_dir()
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.features.build_abt import TARGET
from src.modeling.pipeline.pipeline import (
    create_grid_search,
    create_pipeline,
    get_features,
    get_models,
)
from src.modeling.pipeline.preprocessed import create_preprocessed, load_gold
from src.modeling.pipeline.split import split_dataset

# %%

def main(tracking_uri="http://127.0.0.1:5000", experiment_name="CoffeeAWS"):
    df = load_gold()
    X_train, X_test, y_train, y_test = split_dataset(df)

    print(f"Dataset: {df.shape[0]} linhas e {df.shape[1]} colunas")
    print(f"Treino: {len(X_train)} registros")
    print(f"Teste: {len(X_test)} registros")
    return train_models(
        X_train,
        y_train,
        X_test,
        y_test,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )

# %%

def train_models(X_train, y_train, X_test, y_test, tracking_uri="http://127.0.0.1:5000", experiment_name="CoffeeAWS"):
    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    models = get_models()
    results = {}

    for name, config in models.items():
        run_name = f"{name}"

        with mlflow.start_run(run_name=run_name) as run:
            grid = create_grid_search(
                config["model"],
                config["params"],
            )

            mlflow.log_params({
                "model": name,
                "train_rows": len(X_train),
                "refit": "mae"
            })

            grid.fit(X_train, y_train)
            mlflow.log_params(grid.best_params_)

            for metric in ("mae", "rmse", "r2"):
                score = float(grid.cv_results_[f"mean_test_{metric}"][grid.best_index_])
                if metric in ("mae", "rmse"):
                    score = -score

                metric_name = f"cv_{metric}_hours" if metric != "r2" else "cv_r2"
                mlflow.log_metric(metric_name, score)

            y_pred = grid.best_estimator_.predict(X_test)

            mlflow.log_table(
                data={
                    "indice_registro": X_test.index.to_list(),
                    "sono_real_horas": y_test.to_list(),
                    "sono_previsto_horas": y_pred.tolist(),
                    "erro_absoluto_horas": abs(y_test.to_numpy() - y_pred).tolist(),
                },
                artifact_file="previsoes_teste.json",
            )

            mlflow.sklearn.log_model(
                sk_model=grid.best_estimator_,
                name="model",
                serialization_format="cloudpickle"
            )

            results[run_name] = {
                "grid": grid,
                "run_id": run.info.run_id
            }

            print(f"{run_name}: MAE de validação = {-grid.best_score_:.4f} horas")

    return results

# %%

if __name__ == "__main__":
    results = main()

# %%
