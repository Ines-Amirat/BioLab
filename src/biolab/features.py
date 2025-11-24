
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

TARGET_COL = "relapse_within_12m"
ID_COL = "patient_id"

def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COL, ID_COL])
    y = df[TARGET_COL]
    return X, y

def build_preprocessor(numeric_cols, categorical_cols):
    numeric_tf = StandardScaler()
    categorical_tf = OneHotEncoder(handle_unknown="ignore")
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_tf, numeric_cols),
            ("cat", categorical_tf, categorical_cols),
        ]
    )
    return preprocessor

def train_test_split_biolab(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X, y = split_features_target(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
