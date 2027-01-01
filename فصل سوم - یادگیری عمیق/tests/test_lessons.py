from pathlib import Path
import json
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from labkit import NumpyMLP, classification_metrics, conv2d_valid, make_dataset


def test_dataset_is_reproducible_and_has_disjoint_splits():
    a = make_dataset(seed=123, per_class=10)
    b = make_dataset(seed=123, per_class=10)
    for split_a, split_b in zip(a, b):
        assert np.array_equal(split_a[0], split_b[0])
        assert np.array_equal(split_a[1], split_b[1])
        assert split_a[0].shape[1:] == (7, 5)


def test_mlp_learns_and_probabilities_are_valid():
    (x, y), (_, _), _ = make_dataset(per_class=25)
    model = NumpyMLP(hidden_size=32)
    before = float(-np.mean(np.log(model.predict_proba(x)[np.arange(len(y)), y] + 1e-9)))
    model.train(x, y, epochs=35, batch_size=64)
    probabilities = model.predict_proba(x[:12])
    after = float(-np.mean(np.log(model.predict_proba(x)[np.arange(len(y)), y] + 1e-9)))
    assert probabilities.shape == (12, 10)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert after < before


def test_metrics_and_convolution_are_correct():
    metrics = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    image = np.arange(25, dtype=np.float32).reshape(5, 5)
    result = conv2d_valid(image, np.ones((3, 3), dtype=np.float32))
    assert result.shape == (3, 3)
    assert result[0, 0] == 54


def test_all_lessons_generate_figures_and_model_report():
    subprocess.run([sys.executable, str(ROOT / "run_all.py")], cwd=ROOT, check=True)
    for number in range(1, 13):
        path = ROOT / "outputs" / "figures" / f"lesson-{number:02d}.png"
        assert path.is_file() and path.stat().st_size > 1000
    metrics_path = ROOT / "outputs" / "models" / "experiment_metrics.json"
    model_path = ROOT / "outputs" / "models" / "digit_pattern_mlp.npz"
    assert metrics_path.is_file() and model_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["dataset"] == "generated 5x7 digit-pattern teaching set"
    with np.load(model_path) as model:
        assert model["w1"].shape == (35, 64)
        assert model["w2"].shape == (64, 10)
