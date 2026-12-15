# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "reports" / "figures"
DIAS_POR_MES = 30
GRAMAS_CAFE_POR_XICARA = None

df = pd.read_csv(ROOT / "data" / "bronze" / "coffe.csv", keep_default_na=False)
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")

print("Dimensões:", df.shape)
print("Hipótese das projeções: Coffee_Intake em xícaras/dia; mês de 30 dias.")
print(
    "Resultados da amostra, não estimativas populacionais nem relações de causa e efeito."
)


def mostrar_grafico(fig, nome):
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / f"{nome}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


consumidores = df.loc[df["Coffee_Intake"] > 0]

resumo_pais = df.groupby("Country").agg(
    participantes=("Coffee_Intake", "size"),
    consumidores=("Coffee_Intake", lambda valores: (valores > 0).sum()),
    media_xicaras_dia=("Coffee_Intake", "mean"),
)
resumo_pais["percentual_consumidores"] = (
    resumo_pais["consumidores"] / resumo_pais["participantes"] * 100
)
resumo_pais = resumo_pais.sort_values("media_xicaras_dia", ascending=False)
print("\nConsumo por país:\n", resumo_pais.round(2).to_string())
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
sns.barplot(
    data=resumo_pais.reset_index(), x="media_xicaras_dia", y="Country", ax=axes[0]
)
axes[0].set(title="Consumo médio por participante", xlabel="Xícaras/dia", ylabel="País")
sns.barplot(
    data=resumo_pais.sort_values("consumidores", ascending=False).reset_index(),
    x="consumidores",
    y="Country",
    ax=axes[1],
)
axes[1].set(
    title="Frequência de consumidores na amostra", xlabel="Pessoas", ylabel="País"
)
mostrar_grafico(fig, "01_consumo_por_pais")

frequencia_pais = consumidores["Country"].value_counts()
top_paises = frequencia_pais.head(5).copy()
top_paises.loc["Outros países"] = frequencia_pais.iloc[5:].sum()

fig, ax = plt.subplots(figsize=(9, 7))
ax.pie(top_paises, labels=top_paises.index, autopct="%1.1f%%", startangle=90)
ax.set_title("Distribuição dos consumidores por país na amostra")
mostrar_grafico(fig, "02_pizza_consumidores")

df["Faixa_cafes_dia"] = pd.cut(
    df["Coffee_Intake"],
    bins=[-0.001, 0, 1, 2, 3, 4, 5, float("inf")],
    labels=["0", "(0, 1]", "(1, 2]", "(2, 3]", "(3, 4]", "(4, 5]", ">5"],
)
resumo_sono = df.groupby("Faixa_cafes_dia", observed=True).agg(
    pessoas=("Sleep_Hours", "size"),
    media_horas_sono=("Sleep_Hours", "mean"),
)
print("\nSono por faixa de xícaras/dia:\n", resumo_sono.round(2).to_string())
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(
    data=resumo_sono.reset_index(),
    x="Faixa_cafes_dia",
    y="media_horas_sono",
    ax=axes[0],
)
axes[0].set(
    title="Sono médio por consumo de café", xlabel="Xícaras/dia", ylabel="Horas de sono"
)
sns.boxplot(data=df, x="Faixa_cafes_dia", y="Sleep_Hours", ax=axes[1])
axes[1].set(
    title="Distribuição do sono por consumo",
    xlabel="Xícaras/dia",
    ylabel="Horas de sono",
)
mostrar_grafico(fig, "03_sono_por_consumo")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.histplot(data=df, x="Coffee_Intake", bins=25, ax=axes[0])
axes[0].set(title="Distribuição do consumo", xlabel="Xícaras/dia", ylabel="Pessoas")
sns.histplot(data=df, x="Sleep_Hours", bins=25, ax=axes[1])
axes[1].set(title="Distribuição do sono", xlabel="Horas de sono", ylabel="Pessoas")
mostrar_grafico(fig, "04_histogramas")

df["Cafes_semana"] = df["Coffee_Intake"] * 7
df["Cafes_mes"] = df["Coffee_Intake"] * DIAS_POR_MES

resumo_imc = (
    df.groupby("Coffee_Intake")
    .agg(
        pessoas=("BMI", "size"),
        media_imc=("BMI", "mean"),
        cafes_semana=("Cafes_semana", "first"),
        cafes_mes=("Cafes_mes", "first"),
    )
    .reset_index()
)
print(
    "\nIMC médio por consumo semanal e mensal projetado:\n",
    resumo_imc.round(2).to_string(index=False),
)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, coluna, periodo in zip(axes, ["cafes_semana", "cafes_mes"], ["semana", "mês"]):
    ax.plot(resumo_imc[coluna], resumo_imc["media_imc"], marker=".")
    ax.set(
        title=f"IMC médio por consumo projetado/{periodo}",
        xlabel=f"Xícaras/{periodo}",
        ylabel="IMC médio (kg/m²)",
    )
mostrar_grafico(fig, "05_imc_semana_mes")

fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x="Faixa_cafes_dia", y="BMI", ax=ax)
ax.set(
    title="Distribuição do IMC por consumo de café",
    xlabel="Xícaras/dia",
    ylabel="IMC (kg/m²)",
)
mostrar_grafico(fig, "06_boxplot_imc")

if GRAMAS_CAFE_POR_XICARA is None:
    print(
        "\nPara calcular café em gramas/mês, defina GRAMAS_CAFE_POR_XICARA com uma quantidade conhecida de pó por xícara."
    )
    print(
        "Caffeine_mg é cafeína, não quantidade de café em pó; não foi usada como substituto."
    )
else:
    if GRAMAS_CAFE_POR_XICARA <= 0:
        raise ValueError("GRAMAS_CAFE_POR_XICARA deve ser maior que zero.")
    df["Cafe_gramas_mes"] = df["Cafes_mes"] * GRAMAS_CAFE_POR_XICARA
    dados_consumidores = df.loc[df["Coffee_Intake"] > 0]
    media_gramas_mes = dados_consumidores["Cafe_gramas_mes"].mean()

    print(
        f"\nMédia mensal estimada entre consumidores: {media_gramas_mes:.2f} g de café em pó."
    )
    print(
        f"Estimativa com {GRAMAS_CAFE_POR_XICARA} g/xícara e {DIAS_POR_MES} dias/mês."
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=dados_consumidores, x="Cafe_gramas_mes", bins=25, ax=axes[0])
    axes[0].axvline(
        media_gramas_mes,
        color="red",
        linestyle="--",
        label=f"Média: {media_gramas_mes:.0f} g",
    )
    axes[0].legend()
    axes[0].set(
        title="Consumo mensal estimado",
        xlabel="Gramas de café em pó/mês",
        ylabel="Consumidores",
    )
    media_pais = (
        dados_consumidores.groupby("Country")["Cafe_gramas_mes"]
        .mean()
        .sort_values(ascending=False)
    )
    sns.barplot(x=media_pais.values, y=media_pais.index, ax=axes[1])
    axes[1].set(
        title="Média estimada por consumidor e país",
        xlabel="Gramas de café em pó/mês",
        ylabel="País",
    )
    mostrar_grafico(fig, "07_gramas_cafe_mes")

# %%
