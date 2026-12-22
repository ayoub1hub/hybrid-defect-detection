from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier


def make_model(seed=42):
    return make_pipeline(StandardScaler(), SGDClassifier(loss="hinge", class_weight="balanced",
        random_state=seed, max_iter=100, tol=1e-3, average=True))
