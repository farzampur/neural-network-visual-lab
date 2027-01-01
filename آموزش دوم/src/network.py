from __future__ import annotations
import numpy as np

def sigmoid(z):
    z = np.clip(z, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))

class MLP:
    """Small one-hidden-layer binary classifier with explicit backpropagation."""
    def __init__(self, input_dim=256, hidden_dim=24, seed=11):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2/input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0, np.sqrt(1/hidden_dim), (hidden_dim, 1))
        self.b2 = np.zeros((1, 1))

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2
        p = sigmoid(z2)
        return p, (X, z1, a1, p)

    def predict_proba(self, X):
        return self.forward(np.asarray(X))[0].ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def train(self, X, y, epochs=35, lr=0.12, batch_size=32, seed=19):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1, 1)
        rng = np.random.default_rng(seed)
        history = {"loss": [], "accuracy": [], "weight_snapshots": []}
        for epoch in range(int(epochs)):
            for ids in np.array_split(rng.permutation(len(X)), max(1, int(np.ceil(len(X)/batch_size)))):
                xb, yb = X[ids], y[ids]
                p, (xb, z1, a1, _) = self.forward(xb)
                dz2 = (p-yb) / len(ids)
                dW2 = a1.T @ dz2; db2 = dz2.sum(axis=0, keepdims=True)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0)
                dW1 = xb.T @ dz1; db1 = dz1.sum(axis=0, keepdims=True)
                self.W2 -= lr*dW2; self.b2 -= lr*db2
                self.W1 -= lr*dW1; self.b1 -= lr*db1
            probs = self.predict_proba(X)
            loss = -np.mean(y.ravel()*np.log(probs+1e-8)+(1-y.ravel())*np.log(1-probs+1e-8))
            history["loss"].append(float(loss))
            history["accuracy"].append(float(np.mean((probs>=.5)==y.ravel())))
            history["weight_snapshots"].append((self.W1.copy(), self.W2.copy()))
        return history

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))
