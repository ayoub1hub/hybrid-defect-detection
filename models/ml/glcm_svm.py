from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_model(seed=42):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                                random_state=seed))
