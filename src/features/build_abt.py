# %%

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "silver" / "coffe.parquet"
OUTPUT_PATH = PROJECT_ROOT / "data" / "gold" / "ABT.parquet"

def load_silver():
    df = pd.read_parquet(INPUT_PATH)

    print("Dimensoes:", df.shape)

    print("\nColunas disponiveis:")
    print(df.columns.to_list())

    return df

# %%

def select_features(df):
    df = df.copy()

    target = 'Sleep_Hours'

    features = [
        "Age",
        "Gender",
        "Country",
        "Coffee_Intake",
        "Caffeine_mg",
        "Sleep_Quality",
        "BMI",
        "Heart_Rate",
        "Stress_Level",
        "Physical_Activity_Hours",
        "Health_Issues",
        "Occupation",
        "Smoking",
        "Alcohol_Consumption",
    ]

    expected_columns = features + [target]
    missing_columns = [col for col in expected_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Colunas esperadas ausentes na ABT: {', '.join(missing_columns)}")

    df = df[expected_columns].drop(columns=[target])
    print("Dimensões das features:", df.shape)
    return df

# %%

def save_abt(df):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    return OUTPUT_PATH

def main():
    df = load_silver()
    df = select_features(df)
    output_path = save_abt(df)
    print("Salvo em:", output_path)

if __name__ == "__main__":
    main()

# %%
