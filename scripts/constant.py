from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODEL_REGISTRY: dict[str, type[BaseEstimator]] = {
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
    "LogisticRegression": LogisticRegression,
    "SVC": SVC,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "KNN": KNeighborsClassifier,
    "MLPClassifier": MLPClassifier,
}


def get_estimator(model_name: str) -> type[BaseEstimator]:
    if model_name == "XGBClassifier":
        from xgboost import XGBClassifier

        return XGBClassifier
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")
    return MODEL_REGISTRY[model_name]
