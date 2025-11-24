
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

from .config import BEST_MODEL_PATH
from .data import load_dataset
from .features import train_test_split_biolab, build_preprocessor
from .models import build_logreg, build_random_forest, build_svm
from .utils import compute_metrics, print_metrics

import joblib

def main():
    df = load_dataset()
    numeric_cols = [c for c in df.columns if c not in ("patient_id", "sex", "relapse_within_12m")]
    categorical_cols = ["sex"]

    X_train, X_test, y_train, y_test = train_test_split_biolab(df)

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    candidates = {
        "logreg": build_logreg(),
        "rf": build_random_forest(),
        "svm": build_svm(),
    }

    best_name = None
    best_score = -1.0
    best_pipeline = None

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)
        metrics = compute_metrics(y_test, y_proba, y_pred)
        print_metrics(name, metrics)
        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_name = name
            best_pipeline = pipe

    print(f"Best model: {best_name} (ROC-AUC={best_score:.4f})")
    print("\nClassification report (best model):\n")
    print(classification_report(y_test, best_pipeline.predict(X_test)))

    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    print(f"\n✅ Modèle sauvegardé dans: {BEST_MODEL_PATH}")

if __name__ == "__main__":
    main()
