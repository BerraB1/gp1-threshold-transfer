"""One-class models, trained on normal flows only.

Both models have the same interface, so the rest of the code does not care which one it gets:
    model = make_model("iforest")  or  make_model("autoencoder")
    model.fit(X_normal)            # normal flows only
    model.score(X)                 # one number per flow; HIGHER = MORE ANOMALOUS
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("iforest", "autoencoder")
_ALIASES = {"isolation_forest": "iforest", "if": "iforest", "ae": "autoencoder"}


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


class AutoencoderModel:
    """A small fully connected autoencoder (PyTorch).

    It learns to rebuild normal flows from a short code. A flow that looks different from the
    normal training flows is rebuilt badly, so its score (the mean squared reconstruction error
    over the features) is high.

    Network: d -> 32 -> 16 -> 8 -> 16 -> 32 -> d (ReLU in between), Adam, mean squared error.
    As for Isolation Forest, the scaler is learned from the SOURCE training normals only.
    Scaled values are clipped to +-CLIP, so one extreme flow cannot overflow the score.
    PyTorch is imported only when the model is used, so the rest of the project (and
    Isolation Forest) works without it.
    """
    CLIP = 10.0

    def __init__(self, seed=0, epochs=10, batch_size=512, lr=1e-3, hidden=(32, 16, 8)):
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden = tuple(hidden)
        self.scaler = StandardScaler()
        self.net = None

    @staticmethod
    def _torch():
        try:
            import torch
        except ImportError as e:
            raise ImportError("AutoencoderModel needs PyTorch. Install it with: "
                              "python -m pip install torch") from e
        return torch

    def _prepare(self, X, fit=False):
        Z = self.scaler.fit_transform(X) if fit else self.scaler.transform(X)
        return np.clip(Z, -self.CLIP, self.CLIP).astype(np.float32)

    def _build(self, torch, d):
        nn = torch.nn
        dims = [d, *self.hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):                       # encoder
            layers += [nn.Linear(a, b), nn.ReLU()]
        back = dims[::-1]
        for i, (a, b) in enumerate(zip(back[:-1], back[1:])):        # decoder
            layers.append(nn.Linear(a, b))
            if i < len(back) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def fit(self, X_normal):
        torch = self._torch()
        Z = torch.from_numpy(self._prepare(np.asarray(X_normal, dtype=np.float64), fit=True))
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        self.net = self._build(torch, Z.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        self.net.train()
        for _ in range(self.epochs):
            order = torch.randperm(Z.shape[0], generator=gen)
            for i in range(0, Z.shape[0], self.batch_size):
                batch = Z[order[i:i + self.batch_size]]
                opt.zero_grad()
                loss = loss_fn(self.net(batch), batch)
                loss.backward()
                opt.step()
        return self

    def score(self, X):
        if self.net is None:
            raise RuntimeError("call fit() before score()")
        torch = self._torch()
        Z = torch.from_numpy(self._prepare(np.asarray(X, dtype=np.float64)))
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, Z.shape[0], 8192):
                part = Z[i:i + 8192]
                out.append(((self.net(part) - part) ** 2).mean(dim=1).numpy())
        return np.concatenate(out).astype(np.float64)


def make_model(name, seed=0, **kwargs):
    """Create a model by name: "iforest" or "autoencoder" (aliases: "isolation_forest", "if", "ae")."""
    key = _ALIASES.get(str(name).lower(), str(name).lower())
    if key == "iforest":
        return IsolationForestModel(seed=seed, **kwargs)
    if key == "autoencoder":
        return AutoencoderModel(seed=seed, **kwargs)
    raise ValueError(f"unknown model {name!r}; choose one of {MODEL_NAMES}")
