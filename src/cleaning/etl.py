# %%

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "bronze" / "coffe.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "silver" / "coffe.parquet"


def drop_duplicates(df):
    df = df.copy()
    antes = len(df)
    df = df.drop_duplicates()
    print(f"Duplicados — antes: {antes}, depois: {len(df)}, removidas: {antes - len(df)}")
    return df


def drop_missing_values(df):
    df = df.copy()
    antes = len(df)
    df = df.dropna()
    print(f"Ausentes — antes: {antes}, depois: {len(df)}, removidas: {antes - len(df)}")
    return df


def save_silver(df):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    return OUTPUT_PATH


def main():
    df = pd.read_csv(INPUT_PATH, keep_default_na=False, na_values=[""])
    print("Dimensões iniciais:", df.shape)

    df = drop_duplicates(df)
    df = drop_missing_values(df)
    df = df.drop(columns=["ID", "Sleep_Quality"])

    output_path = save_silver(df)
    print("Dimensões finais:", df.shape)
    print("Salvo em:", output_path)


if __name__ == "__main__":
    main()

# %%
