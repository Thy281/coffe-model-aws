# %%

from sklearn.model_selection import train_test_split

from src.features.build_abt import TARGET
from src.modeling.pipeline.pipeline import get_features

def split_dataset(df, test_size=0.2, random_state=42):
    numeric_features, categorical_features = get_features()
    X = df[numeric_features + categorical_features].copy()
    y = df[TARGET].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )
    return X_train, X_test, y_train, y_test
