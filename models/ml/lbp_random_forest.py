from sklearn.ensemble import RandomForestClassifier


def make_model(seed=42):
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)
