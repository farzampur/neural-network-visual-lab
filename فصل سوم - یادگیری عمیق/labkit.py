"""Offline, deterministic deep-learning teaching lab.

The core experiments use NumPy only. The tiny digit-pattern dataset is generated
from documented 5x7 prototypes for reproducible teaching; it is not MNIST and
must not be presented as a benchmark on real handwritten handwriting.
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs" / "figures"
MODELS = BASE / "outputs" / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
SEED = 20270101

# Readable 5x7 digit prototypes; each class is expanded with reproducible noise.
_DIGITS = [
    ["01110","10001","10011","10101","11001","10001","01110"],
    ["00100","01100","00100","00100","00100","00100","01110"],
    ["01110","10001","00001","00010","00100","01000","11111"],
    ["11110","00001","00001","01110","00001","00001","11110"],
    ["00010","00110","01010","10010","11111","00010","00010"],
    ["11111","10000","10000","11110","00001","00001","11110"],
    ["01110","10000","10000","11110","10001","10001","01110"],
    ["11111","00001","00010","00100","01000","01000","01000"],
    ["01110","10001","10001","01110","10001","10001","01110"],
    ["01110","10001","10001","01111","00001","00001","01110"],
]
TEMPLATES = np.array([[[int(c) for c in row] for row in digit] for digit in _DIGITS], dtype=np.float32)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def make_dataset(seed=SEED, per_class=90, noise=0.16):
    """Return train/validation/test splits of 7x5 digit-like pattern images."""
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for label, template in enumerate(TEMPLATES):
        for _ in range(per_class):
            sample = template.copy()
            # Small, label-preserving pixel corruption and mild intensity noise.
            flip = rng.random(sample.shape) < noise
            sample[flip] = 1.0 - sample[flip]
            sample = np.clip(sample + rng.normal(0, 0.045, sample.shape), 0, 1)
            images.append(sample)
            labels.append(label)
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    order = rng.permutation(len(labels))
    images, labels = images[order], labels[order]
    a, b = int(.70 * len(labels)), int(.85 * len(labels))
    return (images[:a], labels[:a]), (images[a:b], labels[a:b]), (images[b:], labels[b:])


def one_hot(y, classes=10):
    result = np.zeros((len(y), classes), dtype=np.float32)
    result[np.arange(len(y)), y] = 1.0
    return result


class NumpyMLP:
    """A real two-layer classifier trained with mini-batch backpropagation/Adam."""
    def __init__(self, input_size=35, hidden_size=64, classes=10, seed=SEED):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden_size)).astype(np.float32)
        self.b1 = np.zeros((1, hidden_size), dtype=np.float32)
        self.w2 = rng.normal(0, np.sqrt(1 / hidden_size), (hidden_size, classes)).astype(np.float32)
        self.b2 = np.zeros((1, classes), dtype=np.float32)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32).reshape(len(x), -1)
        z1 = x @ self.w1 + self.b1
        h = np.maximum(z1, 0)
        logits = h @ self.w2 + self.b2
        return softmax(logits), (x, z1, h)

    def predict_proba(self, x):
        return self.forward(x)[0]

    def predict(self, x):
        return np.argmax(self.predict_proba(x), axis=1)

    def train(self, x, y, epochs=90, batch_size=64, learning_rate=0.012, seed=SEED, validation_data=None):
        rng = np.random.default_rng(seed)
        y_oh = one_hot(y)
        params = [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        for epoch in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                idx = order[start:start + batch_size]
                xb, yb = x[idx].reshape(len(idx), -1), y_oh[idx]
                probs, (xb, z1, h) = self.forward(xb)
                dz2 = (probs - yb) / len(idx)
                dw2, db2 = h.T @ dz2, np.sum(dz2, axis=0, keepdims=True)
                dh = dz2 @ self.w2.T
                dz1 = dh * (z1 > 0)
                dw1, db1 = xb.T @ dz1, np.sum(dz1, axis=0, keepdims=True)
                grads = [dw1, db1, dw2, db2]
                step += 1
                for i, (param, grad) in enumerate(zip(params, grads)):
                    m[i] = .9 * m[i] + .1 * grad
                    v[i] = .999 * v[i] + .001 * (grad * grad)
                    mhat = m[i] / (1 - .9 ** step)
                    vhat = v[i] / (1 - .999 ** step)
                    param -= learning_rate * mhat / (np.sqrt(vhat) + 1e-8)
            p = self.predict_proba(x)
            history["loss"].append(float(-np.mean(np.sum(y_oh * np.log(p + 1e-9), axis=1))))
            history["accuracy"].append(float(np.mean(np.argmax(p, axis=1) == y)))
            if validation_data is not None:
                x_val, y_val = validation_data
                pv = self.predict_proba(x_val)
                history["val_loss"].append(float(-np.mean(np.log(pv[np.arange(len(y_val)), y_val] + 1e-9))))
                history["val_accuracy"].append(float(np.mean(np.argmax(pv, axis=1) == y_val)))
        return history

    def save(self, path):
        np.savez_compressed(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)


_MODEL = None
_EXPERIMENT = None


def get_experiment():
    global _MODEL, _EXPERIMENT
    if _EXPERIMENT is not None:
        return _EXPERIMENT
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = make_dataset()
    model = NumpyMLP()
    history = model.train(x_train, y_train)
    p_val, p_test = model.predict_proba(x_val), model.predict_proba(x_test)
    _MODEL = model
    _EXPERIMENT = {
        "model": model, "history": history,
        "x_train": x_train, "y_train": y_train,
        "x_val": x_val, "y_val": y_val,
        "x_test": x_test, "y_test": y_test,
        "p_val": p_val, "p_test": p_test,
    }
    metrics = classification_metrics(y_test, np.argmax(p_test, axis=1), 10)
    metrics.update({"dataset": "generated 5x7 digit-pattern teaching set", "seed": SEED,
                    "train_samples": len(y_train), "validation_samples": len(y_val),
                    "test_samples": len(y_test), "epochs": len(history["loss"])})
    (MODELS / "experiment_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    model.save(MODELS / "digit_pattern_mlp.npz")
    return _EXPERIMENT


def classification_metrics(y_true, y_pred, classes):
    cm = np.zeros((classes, classes), dtype=np.int64)
    for a, b in zip(y_true, y_pred):
        cm[int(a), int(b)] += 1
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "confusion_matrix": cm.tolist(),
    }


def conv2d_valid(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    out = np.zeros((h-kh+1, w-kw+1), dtype=np.float32)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(image[i:i+kh, j:j+kw] * kernel)
    return out


def feature_maps(image):
    kernels = [
        np.array([[-1,0,1],[-1,0,1],[-1,0,1]], dtype=np.float32),
        np.array([[-1,-1,-1],[0,0,0],[1,1,1]], dtype=np.float32),
        np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float32),
        np.ones((3,3), dtype=np.float32) / 9,
    ]
    return [np.maximum(conv2d_valid(image, k), 0) for k in kernels]


def _save(fig, n):
    fig.tight_layout()
    path = OUT / f"lesson-{n:02d}.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(path)
    return path


def _lesson_01():
    x = np.linspace(-6, 6, 300)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, fn in [("Sigmoid", lambda z: 1/(1+np.exp(-z))), ("tanh", np.tanh),
                     ("ReLU", lambda z: np.maximum(0,z))]:
        axes[0].plot(x, fn(x), label=name)
    axes[0].legend(); axes[0].set_title("Activation functions"); axes[0].grid(alpha=.2)
    weights = np.array([.8, -1.1, .6]); inputs = np.array([1., .5, 2.])
    raw = float(inputs @ weights)
    axes[1].bar(["weighted sum", "ReLU output"], [raw, max(0, raw)])
    axes[1].axhline(0, color="black", lw=.7); axes[1].set_title("One neuron's output")
    return fig


def _lesson_02():
    a = np.arange(24).reshape(2,3,4)
    b = a.transpose(1,0,2)
    fig, axes = plt.subplots(1, 2, figsize=(9,4))
    axes[0].imshow(a[0], cmap="viridis")
    axes[0].set_title(f"Tensor slice | shape={a.shape}")
    axes[1].imshow(b[0], cmap="magma")
    axes[1].set_title(f"After transpose | shape={b.shape}")
    return fig


def _lesson_03():
    exp = get_experiment()
    model = exp["model"]
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    sizes = [35, model.w1.shape[1], model.w2.shape[1]]
    positions = [np.linspace(0,1,s) for s in sizes]
    for layer, ys in enumerate(positions):
        axes[0].scatter(np.full(len(ys),layer), ys, s=12)
        if layer:
            for y0 in positions[layer-1][::max(1,len(positions[layer-1])//12)]:
                for y1 in ys[::max(1,len(ys)//12)]:
                    axes[0].plot([layer-1,layer],[y0,y1],alpha=.08,color="gray")
    axes[0].set_xticks([0,1,2],["35 inputs","64 hidden","10 classes"])
    axes[0].set_title("Trained MLP architecture"); axes[0].axis("off")
    axes[1].plot(exp["history"]["loss"], label="training loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Cross-entropy"); axes[1].legend()
    axes[1].set_title("Actual training curve")
    return fig


def _lesson_04():
    exp = get_experiment()
    fig, axes = plt.subplots(2,5,figsize=(9,4))
    for digit, ax in enumerate(axes.flat):
        idx = np.where(exp["y_test"] == digit)[0][0]
        image = exp["x_test"][idx]
        pred = int(exp["model"].predict(image[None])[0])
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"true {digit} / pred {pred}", fontsize=8); ax.axis("off")
    fig.suptitle("Test examples from the generated 5x7 teaching set")
    return fig


def _lesson_05():
    exp = get_experiment()
    image = exp["x_test"][np.where(exp["y_test"] == 8)[0][0]]
    kernel = np.array([[-1,0,1],[-1,0,1],[-1,0,1]], dtype=np.float32)
    response = conv2d_valid(image, kernel)
    fig, axes = plt.subplots(1,3,figsize=(9,3))
    axes[0].imshow(image,cmap="gray_r"); axes[0].set_title("Input image")
    axes[1].imshow(kernel,cmap="coolwarm"); axes[1].set_title("Vertical-edge kernel")
    axes[2].imshow(response,cmap="coolwarm"); axes[2].set_title("Convolution response")
    for ax in axes: ax.axis("off")
    return fig


def _lesson_06():
    exp = get_experiment()
    image = exp["x_test"][np.where(exp["y_test"] == 8)[0][0]]
    maps = feature_maps(image)
    fig, axes = plt.subplots(1,5,figsize=(11,3))
    axes[0].imshow(image,cmap="gray_r"); axes[0].set_title("Input")
    for i,(ax,m) in enumerate(zip(axes[1:],maps),1):
        ax.imshow(m,cmap="magma"); ax.set_title(f"Map {i}")
    for ax in axes: ax.axis("off")
    fig.suptitle("Responses from four fixed teaching filters (not learned CNN weights)")
    return fig


def _lesson_07():
    # A deliberately small training subset makes the train/validation gap observable.
    (x, y), (xv, yv), _ = make_dataset(seed=SEED+7, per_class=45, noise=.20)
    x, y = x[:70], y[:70]
    xv, yv = xv[:150], yv[:150]
    model = NumpyMLP(hidden_size=128, seed=SEED+7)
    hist = model.train(x, y, epochs=180, batch_size=35, learning_rate=.018, seed=SEED+7, validation_data=(xv, yv))
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(hist["loss"],label="training loss")
    ax.plot(hist["val_loss"],label="validation loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy"); ax.set_title("Small-data fit: training vs validation curves")
    ax.legend(); ax.grid(alpha=.2)
    return fig


def _lesson_08():
    exp = get_experiment()
    image = exp["x_test"][np.where(exp["y_test"] == 3)[0][0]]
    rng = np.random.default_rng(SEED+8)
    noisy = np.clip(image + rng.normal(0,.22,image.shape),0,1)
    shifted = np.roll(image,1,axis=1)
    fig, axes = plt.subplots(1,3,figsize=(8,3))
    for ax, im, title in zip(axes,[image,noisy,shifted],["Original","Noise augmentation","One-pixel shift"]):
        ax.imshow(im,cmap="gray_r",vmin=0,vmax=1); ax.set_title(title); ax.axis("off")
    return fig


def _lesson_09():
    # Frozen, deterministic feature extractor + trainable linear classification head.
    # This teaches the freeze/train boundary; it is not a pretrained external model.
    (xt, yt), (xv, yv), _ = make_dataset(seed=SEED+9, per_class=70)
    rng = np.random.default_rng(SEED+9)
    projection = rng.normal(0, .22, (35,48)).astype(np.float32)
    def extract(x):
        return np.maximum(x.reshape(len(x),-1) @ projection,0)
    ft, fv = extract(xt), extract(xv)
    w = np.zeros((48,10),dtype=np.float32); b=np.zeros((1,10),dtype=np.float32)
    oh = one_hot(yt); losses=[]
    for _ in range(160):
        p=softmax(ft@w+b); d=(p-oh)/len(yt)
        w -= .35*(ft.T@d); b -= .35*np.sum(d,axis=0,keepdims=True)
        losses.append(float(-np.mean(np.sum(oh*np.log(p+1e-9),axis=1))))
    fig, axes=plt.subplots(1,2,figsize=(9,3))
    axes[0].bar(["Frozen extractor","Trainable head"],[projection.size,w.size])
    axes[0].set_title("Parameter groups (illustrative)")
    axes[1].plot(losses); axes[1].set_title(f"Head training | val acc={np.mean(np.argmax(softmax(fv@w+b),1)==yv):.2f}")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    return fig


def _lesson_10():
    exp=get_experiment()
    y,pred=exp["y_test"],np.argmax(exp["p_test"],axis=1)
    metrics=classification_metrics(y,pred,10); cm=np.asarray(metrics["confusion_matrix"])
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    im=axes[0].imshow(cm,cmap="Blues"); fig.colorbar(im,ax=axes[0])
    axes[0].set_title("Test confusion matrix"); axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    axes[1].bar(["Accuracy","Precision","Recall","F1"],[metrics["accuracy"],metrics["precision_macro"],metrics["recall_macro"],metrics["f1_macro"]])
    axes[1].set_ylim(0,1); axes[1].set_title("Metrics computed from test predictions")
    return fig


def _lesson_11():
    exp=get_experiment()
    image=exp["x_test"][np.where(exp["y_test"]==8)[0][0]].copy()
    target=int(exp["model"].predict(image[None])[0])
    base=float(exp["model"].predict_proba(image[None])[0,target])
    sal=np.zeros_like(image)
    eps=.08
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            changed=image.copy(); changed[i,j]=min(1,changed[i,j]+eps)
            sal[i,j]=abs(float(exp["model"].predict_proba(changed[None])[0,target])-base)/eps
    fig,axes=plt.subplots(1,3,figsize=(9,3))
    axes[0].imshow(image,cmap="gray_r"); axes[0].set_title("Input")
    axes[1].imshow(sal,cmap="inferno"); axes[1].set_title("Finite-difference sensitivity")
    axes[2].imshow(image,cmap="gray_r"); axes[2].imshow(sal,cmap="inferno",alpha=.65); axes[2].set_title(f"Overlay | predicted {target}")
    for ax in axes: ax.axis("off")
    return fig


def _lesson_12():
    exp=get_experiment()
    metrics=classification_metrics(exp["y_test"],np.argmax(exp["p_test"],axis=1),10)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(exp["history"]["loss"],label="train loss")
    axes[0].set_title("Final model training"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    names=["Accuracy","Precision","Recall","F1"]
    vals=[metrics["accuracy"],metrics["precision_macro"],metrics["recall_macro"],metrics["f1_macro"]]
    axes[1].bar(names,vals); axes[1].set_ylim(0,1); axes[1].set_title("Held-out test metrics")
    fig.suptitle("Offline CPU project: 5x7 digit-pattern classification")
    return fig


_BUILDERS = {
    1:_lesson_01,2:_lesson_02,3:_lesson_03,4:_lesson_04,
    5:_lesson_05,6:_lesson_06,7:_lesson_07,8:_lesson_08,
    9:_lesson_09,10:_lesson_10,11:_lesson_11,12:_lesson_12,
}


def run(n):
    if n not in _BUILDERS:
        raise ValueError("lesson number must be 1..12")
    return _save(_BUILDERS[n](),n)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Run one offline deep-learning lesson")
    parser.add_argument("number",type=int,choices=range(1,13))
    run(parser.parse_args().number)
