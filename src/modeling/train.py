# %%

from pathlib import Path
from time import perf_counter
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
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.modeling.pipeline.pipeline import (
    create_grid_search,
    run_optuna,
    get_models,
)
from src.modeling.pipeline.preprocessed import load_gold
from src.modeling.pipeline.split import split_dataset

# %%

def main(tracking_uri="http://127.0.0.1:5000", experiment_name="CoffeeAWS",
         n_trials=20, cv=5, n_jobs=2, timeout=None):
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
        n_trials=n_trials, cv=cv, n_jobs=n_jobs, timeout=timeout,
    )

# %%

def train_models(
        X_train, y_train, X_test, y_test,
        tracking_uri="http://127.0.0.1:5000",
        experiment_name="CoffeeAWS",
        n_trials=20, cv=5, n_jobs=2, timeout=None
):

    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    models = get_models()
    grid_models = {
        f"{name}_Grid": {
            "model": clone(config["model"]),
            "params_grid": config["params"],
            "model_name": name,
        }
        for name, config in models.items()
        if "params" in config
    }
    models.update(grid_models)
    results = {}

    for name, config in models.items():
        use_grid = "params_grid" in config
        run_name = name if use_grid else f"{name}_Optuna"

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({
                "model": config.get("model_name", name),
                "search": "grid" if use_grid else "optuna",
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "selection_metric": "mae",
                "cv": cv,
                "cv_n_jobs": n_jobs,
            })

            study = None
            grid = None
            search_started = perf_counter()
            if use_grid:
                grid = create_grid_search(
                    config["model"], config["params_grid"], cv=cv, n_jobs=n_jobs,
                )
                grid.fit(X_train, y_train)
                best_pipeline = grid.best_estimator_
                mlflow.log_params(grid.best_params_)
                mlflow.log_param("n_candidates", len(grid.cv_results_["params"]))
                if name == "Dummy":
                    mlflow.log_param("model__strategy", best_pipeline.named_steps["model"].strategy)
                cv_metrics = {
                    metric: float(grid.cv_results_[f"mean_test_{metric}"][grid.best_index_])
                    * (-1 if metric != "r2" else 1)
                    for metric in ("mae", "rmse", "r2")
                }
            else:
                study, best_pipeline = run_optuna(
                    config["model"], config["params"], X_train, y_train,
                    n_trials=n_trials, cv=cv, n_jobs=n_jobs, timeout=timeout,
                )
                mlflow.log_params(study.best_params)
                mlflow.log_params({
                    "n_trials_requested": n_trials,
                    "n_trials_executed": len(study.trials),
                    "sampler_seed": 42,
                    "timeout_seconds": timeout if timeout is not None else "none",
                })
                cv_metrics = study.best_trial.user_attrs
                mlflow.log_param("n_candidates", len(study.trials))

            mlflow.log_metric("search_refit_seconds", perf_counter() - search_started)

            if study is not None:
                mlflow.log_dict({
                    "direction": study.direction.name,
                    "best_trial": study.best_trial.number,
                    "trials": [
                        {
                            "number": trial.number,
                            "state": trial.state.name,
                            "value": trial.value,
                            "params": trial.params,
                            "metrics": trial.user_attrs,
                        }
                        for trial in study.trials
                    ],
                }, "optuna/trials.json")

            for metric in ("mae", "rmse", "r2"):
                metric_name = f"cv_{metric}_hours" if metric != "r2" else "cv_r2"
                mlflow.log_metric(metric_name, cv_metrics[metric])

            y_pred = best_pipeline.predict(X_test)
            mlflow.log_metrics({
                "test_mae_hours": float(mean_absolute_error(y_test, y_pred)),
                "test_rmse_hours": float(root_mean_squared_error(y_test, y_pred)),
                "test_r2": float(r2_score(y_test, y_pred)),
            })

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
                sk_model=best_pipeline,
                signature=infer_signature(X_test, y_pred),
                input_example=X_train.head(5),
                name="model",
                serialization_format="cloudpickle"
            )

            results[run_name] = {
                "study": study,
                "grid": grid,
                "model": best_pipeline,
                "run_id": run.info.run_id
            }

            print(f"{run_name}: MAE de validação = {cv_metrics['mae']:.4f} horas")

    return results

# %%

if __name__ == "__main__":
    results = main()

# %%
