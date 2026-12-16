# %%

from sklearn.model_selection import GridSearchCV

def main():
    from src.training.preprocessed import load_gold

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
    from src.training.split import split_dataset

    X_train, X_test, y_train, y_test = split_dataset(df)

    print("Treino:", X_train.shape, "Teste:", X_test.shape)

    return X_train, X_test, y_train, y_test


def _upload_preprocessed(X_train, X_test):
    from src.training.preprocessed import create_preprocessed

    preprocessor = create_preprocessed()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Treino pré-processado:", X_train_processed.shape)
    print("Teste pré-processado:", X_test_processed.shape)

    return preprocessor, X_train_processed, X_test_processed

if __name__ == "__main__":
    main()
