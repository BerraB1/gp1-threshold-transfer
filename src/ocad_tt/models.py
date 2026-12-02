"""One-class models, trained on normal flows only."""
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class IsolationForestModel:
    def __init__(self, seed=0):
        self.scaler = StandardScaler()
        self.model = IsolationForest(n_estimators=100, random_state=seed)

    def fit(self, X_normal):
        # scaler is learned from SOURCE training data only
        self.model.fit(self.scaler.fit_transform(X_normal))
        return self

    def score(self, X):
        # sklearn: higher score_samples = more normal, so we flip the sign
        return -self.model.score_samples(self.scaler.transform(X))


# TODO (week 25 Dec): AutoencoderModel (PyTorch)
