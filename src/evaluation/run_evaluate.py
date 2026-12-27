# %%

import mlflow
import sys
from pathlib import Path

current_path = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
project_root = next(
    path for path in (current_path, *current_path.parents)
    if (path / "src" / "modeling").is_dir()
)

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.evaluation.evaluate import evaluate_registros
from src.modeling.pipeline.split import split_dataset
from src.modeling.pipeline.preprocessed import load_gold

# %%

def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    experiment = mlflow.get_experiment_by_name("CoffeeAWS")
    if experiment is None:
        raise RuntimeError("Experimento 'CoffeeAWS' não encontrado no MLflow.")

    registros = {}
    for name in (
        "Ridge_Optuna", "Ridge_Grid",
        "RandomForest_Optuna", "RandomForest_Grid",
        "XGBoost_Optuna", "XGBoost_Grid", "Dummy",
    ):
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"attributes.status = 'FINISHED' AND tags.mlflow.runName = '{name}'",
            order_by=["start_time DESC"],
            output_format="list",
        )
        run = next((run for run in runs if "cv_mae_hours" in run.data.metrics), None)
        if run is None:
            raise RuntimeError(f"Treinamento concluído não encontrado: {name}")
        registros[name] = {"run_id": run.info.run_id}

    df = load_gold()
    _, X_test, _, y_test = split_dataset(df)

    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="avaliacao_dos_registros"):
        metrics = evaluate_registros(registros, X_test, y_test)

    for name, values in metrics.items():
        print(f"\n{name}")
        for metric, value in values.items():
            print(f"{metric}: {value:.6f}")
    return metrics


if __name__ == "__main__":
    metrics = main()

# %%
