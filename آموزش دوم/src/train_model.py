from pathlib import Path
import numpy as np
from .data import make_dataset
from .network import MLP

def train_and_save(output="outputs/models/shapes_mlp.npz", seed=31):
    X, y = make_dataset(2400, size=16, seed=seed)
    ids = np.random.default_rng(seed).permutation(len(X))
    train, test = ids[:2000], ids[2000:]
    model = MLP(input_dim=256, hidden_dim=32, seed=seed)
    history = model.train(X[train], y[train], epochs=55, lr=0.10, batch_size=32, seed=seed+1)
    accuracy = model.accuracy(X[test], y[test])
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2,
                        accuracy=np.array([accuracy]))
    return model, history, accuracy

if __name__ == "__main__":
    _, _, score = train_and_save()
    print(f"Test accuracy: {score:.3%}")
