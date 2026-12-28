import json
import tempfile
import sqlite3
from types import SimpleNamespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "reports" / "figures" / "models"
TRACKING_URI = "http://127.0.0.1:5000"
RUNS = {'Ridge_Optuna': {'training': '988ac91a0c3c47398b073baf6d794b3c',
                  'evaluation': '988ac91a0c3c47398b073baf6d794b3c'},
 'Ridge_Grid': {'training': '74d07c4fe11e43a0922d31b63477f49e',
                'evaluation': '74d07c4fe11e43a0922d31b63477f49e'},
 'RandomForest_Optuna': {'training': '64d0d4b406ba43d683b764e91b730e04',
                         'evaluation': '64d0d4b406ba43d683b764e91b730e04'},
 'RandomForest_Grid': {'training': '4b9f16ed50734bb895f272d36ddb6d66',
                       'evaluation': '4b9f16ed50734bb895f272d36ddb6d66'},
 'XGBoost_Optuna': {'training': 'a2b98098bec747e4b4a363f91bf5c8a4',
                    'evaluation': 'a2b98098bec747e4b4a363f91bf5c8a4'},
 'XGBoost_Grid': {'training': '9be6ca72ce66477e9e3eee0b9a3ce3a1',
                  'evaluation': '9be6ca72ce66477e9e3eee0b9a3ce3a1'},
 'Dummy': {'training': 'f6eb48ec438e4ab791e06624df18417f',
           'evaluation': 'f6eb48ec438e4ab791e06624df18417f'}}


def load_results():
    database = PROJECT_ROOT / "mlflow.db"
    client = None if database.is_file() else MlflowClient(tracking_uri=TRACKING_URI)
    metrics_rows = []
    predictions = []
    reference = None

    for name, ids in RUNS.items():
        if client is None:
            def read_run(run_id):
                with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
                    rows = connection.execute(
                        "SELECT key, value FROM metrics WHERE run_uuid = ? ORDER BY timestamp, step",
                        (run_id,),
                    ).fetchall()
                return SimpleNamespace(data=SimpleNamespace(metrics=dict(rows)), info=SimpleNamespace(run_id=run_id))

            training = read_run(ids["training"])
            evaluation = read_run(ids["evaluation"])
            paths = list((PROJECT_ROOT / "mlartifacts").glob(f"*/{ids['training']}/artifacts/previsoes_teste.json"))
            if len(paths) != 1:
                raise FileNotFoundError(f"Tabela local não encontrada para {name}.")
            table = json.loads(paths[0].read_text())
        else:
            training = client.get_run(ids["training"])
            evaluation = client.get_run(ids["evaluation"])
            with tempfile.TemporaryDirectory() as directory:
                path = client.download_artifacts(ids["training"], "previsoes_teste.json", directory)
                table = json.loads(Path(path).read_text())
        frame = pd.DataFrame(table["data"], columns=table["columns"])

        frame = frame.sort_values("indice_registro").reset_index(drop=True)
        if frame["indice_registro"].duplicated().any():
            raise ValueError(f"Índices de teste duplicados em {name}.")

        actual = frame[["indice_registro", "sono_real_horas"]]
        if reference is None:
            reference = actual
        elif not actual.equals(reference):
            raise ValueError("Os modelos não usam os mesmos registros e targets de teste.")

        calculated = {
            "mae_hours": mean_absolute_error(frame.sono_real_horas, frame.sono_previsto_horas),
            "rmse_hours": root_mean_squared_error(frame.sono_real_horas, frame.sono_previsto_horas),
            "r2": r2_score(frame.sono_real_horas, frame.sono_previsto_horas),
        }
        for metric, value in calculated.items():
            if not np.isclose(value, evaluation.data.metrics[f"test_{metric}"]):
                raise ValueError(f"A tabela de {name} não corresponde às métricas da avaliação.")

        for split, run in (("Validação CV", training), ("Teste", evaluation)):
            prefix = "cv" if split == "Validação CV" else "test"
            metrics_rows.append({
                "modelo": name,
                "conjunto": split,
                "mae_hours": run.data.metrics[f"{prefix}_mae_hours"],
                "rmse_hours": run.data.metrics[f"{prefix}_rmse_hours"],
                "r2": run.data.metrics[f"{prefix}_r2"],
                "run_id": run.info.run_id,
            })

        frame["modelo"] = name
        frame["residuo_horas"] = frame.sono_real_horas - frame.sono_previsto_horas
        frame["erro_absoluto_horas"] = frame.residuo_horas.abs()
        predictions.append(frame)

    return pd.DataFrame(metrics_rows), pd.concat(predictions, ignore_index=True)


def save_figure(fig, name):
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_metrics(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    for ax, metric, title in zip(
        axes,
        ["mae_hours", "rmse_hours", "r2"],
        ["MAE: menor é melhor", "RMSE: menor é melhor", "R²: maior é melhor"],
    ):
        sns.barplot(data=metrics, x="modelo", y=metric, hue="conjunto", ax=ax)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.4f", fontsize=8, padding=3)
        ax.set(title=title, xlabel="Modelo", ylabel="Horas" if metric != "r2" else "R²")
        ax.set_ylim(min(-0.05, metrics[metric].min() * 1.2), 1) if metric == "r2" else ax.set_ylim(0, metrics[metric].max() * 1.2)
        ax.tick_params(axis="x", rotation=45)
    save_figure(fig, "01_metricas_cv_teste")


def plot_predictions(predictions):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=True, sharey=True)
    axes = axes.ravel()
    low = predictions[["sono_real_horas", "sono_previsto_horas"]].min().min()
    high = predictions[["sono_real_horas", "sono_previsto_horas"]].max().max()
    for ax, name in zip(axes, RUNS):
        frame = predictions.loc[predictions.modelo == name]
        sns.scatterplot(data=frame, x="sono_real_horas", y="sono_previsto_horas", alpha=0.2, s=14, ax=ax)
        ax.plot([low, high], [low, high], "r--", label="Previsão perfeita")
        ax.set(title=f"{name}: real × previsto", xlabel="Sono real (horas)", ylabel="Sono previsto (horas)")
        ax.legend()
    for ax in axes[len(RUNS):]:
        ax.set_visible(False)
    save_figure(fig, "02_real_previsto")


def plot_errors(predictions):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=predictions, x="residuo_horas", hue="modelo", bins=35, element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].axvline(0, color="black", linestyle="--")
    axes[0].set(title="Distribuição dos resíduos no teste", xlabel="Real − previsto (horas)", ylabel="Densidade")
    sns.boxplot(data=predictions, x="modelo", y="erro_absoluto_horas", ax=axes[1])
    axes[1].set(title="Dispersão dos erros absolutos no teste", xlabel="Modelo", ylabel="Erro absoluto (horas)")
    axes[1].tick_params(axis="x", rotation=45)
    save_figure(fig, "03_distribuicao_erros")


def plot_sleep_groups(predictions):
    frame = predictions.copy()
    frame["faixa_sono_real"] = pd.cut(
        frame.sono_real_horas, bins=[0, 5, 6, 7, 8, float("inf")],
        labels=["Até 5h", "(5, 6]h", "(6, 7]h", "(7, 8]h", "Mais de 8h"],
    )
    summary = frame.groupby(["modelo", "faixa_sono_real"], observed=True).agg(
        pessoas=("indice_registro", "size"), mae_horas=("erro_absoluto_horas", "mean")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=summary, x="faixa_sono_real", y="mae_horas", hue="modelo", ax=ax)
    ax.set(title="MAE por faixa de sono real no teste", xlabel="Sono real", ylabel="MAE (horas)")
    save_figure(fig, "04_erros_faixas_sono")
    return summary


def load_search_results():
    rows = []
    database = PROJECT_ROOT / "mlflow.db"
    client = None if database.is_file() else MlflowClient(tracking_uri=TRACKING_URI)
    for name, ids in RUNS.items():
        run_id = ids["training"]
        if client is None:
            with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
                metrics = dict(connection.execute(
                    "SELECT key, value FROM latest_metrics WHERE run_uuid = ?", (run_id,)
                ).fetchall())
                params = dict(connection.execute(
                    "SELECT key, value FROM params WHERE run_uuid = ?", (run_id,)
                ).fetchall())
        else:
            run = client.get_run(run_id)
            metrics, params = run.data.metrics, run.data.params
        rows.append({
            "execucao": name,
            "modelo": params["model"],
            "busca": params["search"],
            "configuracoes_avaliadas": int(params["n_candidates"]),
            "cv_mae_hours": metrics["cv_mae_hours"],
            "search_refit_seconds": metrics["search_refit_seconds"],
            "run_id": run_id,
        })
    return pd.DataFrame(rows)


def plot_search_times(search_results):
    frame = search_results.loc[search_results.modelo != "Dummy"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, name in zip(axes, ("Ridge", "RandomForest", "XGBoost")):
        subset = frame.loc[frame.modelo == name]
        sns.barplot(data=subset, x="busca", y="search_refit_seconds", ax=ax)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=3)
        ax.set(title=name, xlabel="Busca", ylabel="Busca + refit (segundos)")
        ax.set_ylim(0, subset.search_refit_seconds.max() * 1.2)
    save_figure(fig, "05_tempo_grid_optuna")


def main():
    sns.set_theme(style="whitegrid", palette="Set2")
    metrics, predictions = load_results()
    print(metrics.to_string(index=False))
    plot_metrics(metrics)
    search_results = load_search_results()
    print(search_results.to_string(index=False))
    plot_search_times(search_results)
    plot_predictions(predictions)
    plot_errors(predictions)
    summary = plot_sleep_groups(predictions)
    print(summary.to_string(index=False))
    return metrics, predictions, summary


if __name__ == "__main__":
    main()
