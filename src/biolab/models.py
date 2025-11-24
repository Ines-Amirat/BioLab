
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def build_logreg():
    return LogisticRegression(max_iter=500)

def build_random_forest():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        random_state=42,
    )

def build_svm():
    return SVC(kernel="rbf", probability=True, random_state=42)
