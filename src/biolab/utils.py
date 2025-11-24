
from typing import Dict
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def compute_metrics(y_true, y_proba, y_pred) -> Dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics

def print_metrics(name: str, metrics: Dict[str, float]):
    print(f"=== {name} ===")
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")
    print()
