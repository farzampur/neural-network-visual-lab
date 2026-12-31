from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import make_dataset
from src.network import MLP

OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)

def main():
    # Same deterministic 80/20 split used by the dashboard's default seed.
    X, y = make_dataset(1000, seed=7)
    ids = np.random.default_rng(7).permutation(len(X))
    train_ids, test_ids = ids[:800], ids[800:]
    model = MLP(hidden_dim=24, seed=7)
    history = model.train(X[train_ids], y[train_ids], epochs=35, lr=0.12)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, 36), history["loss"], marker="o", ms=3)
    ax.set(title="Training loss (binary cross-entropy)", xlabel="Epoch", ylabel="Loss")
    ax.grid(alpha=.25)
    save(fig, "training-loss")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, 36), history["accuracy"], marker="o", ms=3)
    ax.set(title="Training accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05))
    ax.grid(alpha=.25)
    save(fig, "training-accuracy")

    pred = model.predict(X[test_ids])
    cm = np.zeros((2, 2), dtype=int)
    for truth, guess in zip(y[test_ids], pred):
        cm[int(truth), int(guess)] += 1
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Square", "Circle"],
           yticklabels=["Square", "Circle"], xlabel="Predicted label",
           ylabel="True label", title="Test confusion matrix")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=14)
    fig.colorbar(im, ax=ax, label="Samples")
    save(fig, "test-confusion-matrix")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(model.W1.ravel(), bins=45, alpha=.75, label="W1 (input → hidden)")
    ax.hist(model.W2.ravel(), bins=25, alpha=.75, label="W2 (hidden → output)")
    ax.set(title="Learned weight distributions", xlabel="Weight value", ylabel="Count")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    save(fig, "weight-distribution")

    fig, axes = plt.subplots(2, 5, figsize=(9, 4.2))
    for label, row in [(0, 0), (1, 1)]:
        candidates = np.where(y[train_ids] == label)[0][:5]
        for col, idx in enumerate(candidates):
            axes[row, col].imshow(X[train_ids[idx]].reshape(16, 16), cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel("Square" if label == 0 else "Circle")
    fig.suptitle("Example generated input samples (16×16)")
    save(fig, "sample-dataset")

    print(f"Test accuracy: {np.mean(pred == y[test_ids]):.4f}")
    print(f"Confusion matrix (rows=true, columns=predicted): {cm.tolist()}")

if __name__ == "__main__":
    main()
