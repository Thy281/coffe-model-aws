# %%

import mlflow
import mlflow.sklearn
import sys
from pathlib import Path

current_path = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
project_root = next(
    path for path in (current_path, *current_path.parents)
    if (path / "src" / "modeling").is_dir()
)

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

# %%

def evaluate_model(model, X_test, y_test, split):
    if mlflow.active_run() is None:
        raise RuntimeError("A avaliação deve ocorrer dentro de mlflow.start_run().")

    predictions = model.predict(X_test)

    metrics = {
        f"{split}_mae_hours": float(mean_absolute_error(y_test, predictions)),
        f"{split}_rmse_hours": float(root_mean_squared_error(y_test, predictions)),
        f"{split}_r2": float(r2_score(y_test, predictions)),
    }

    mlflow.log_metrics(metrics)
    return metrics

# %%

def evaluate_registros(
    registros, X_test, y_test, split="test"
):
    if mlflow.active_run() is None:
        raise RuntimeError("A avaliação deve ocorrer dentro de mlflow.start_run().")

    results = {}
    for name, run_id in registros.items():

        model_uri = f"runs:/{run_id['run_id']}/model"
        model = mlflow.sklearn.load_model(model_uri)

        with mlflow.start_run(run_name=f"evaluation_{name}", nested=True):
            mlflow.log_params({
                "model": name,
                "split": split,
            })

            print(f"Avaliando {name}...")
            metrics = evaluate_model(
                model, X_test, y_test, split
            )
        results[name] = metrics

        print(f"\nModelo: {name} | Conjunto: {split}")
        print(metrics)

    return results

# %%
