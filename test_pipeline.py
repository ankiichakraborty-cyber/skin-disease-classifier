import subprocess
import sys

import cv2
import numpy as np

from preprocess import SIZE, preprocess, remove_hair
from train import CLASSES, build_model, class_weights, evaluate


def test_preprocess_gives_a_fixed_size():
    image = np.full((450, 600, 3), 180, np.uint8)
    assert preprocess(image).shape == (SIZE, SIZE, 3)


def test_remove_hair_paints_over_a_dark_strand():
    image = np.full((64, 64, 3), 200, np.uint8)
    cv2.line(image, (5, 0), (60, 63), (30, 20, 20), 1)
    assert image.min() < 50
    assert remove_hair(image).min() > 150


def test_rare_classes_weigh_more():
    weights = class_weights(np.array([0] * 90 + [1] * 10))
    assert weights[1] > weights[0]


def test_model_returns_probabilities():
    out = build_model().predict(np.zeros((2, SIZE, SIZE, 3), np.uint8), verbose=0)
    assert out.shape == (2, len(CLASSES))
    assert np.allclose(out.sum(axis=1), 1, atol=1e-4)


def test_evaluate_counts_every_image():
    labels = np.arange(14) % 7
    results = evaluate(build_model(), np.zeros((14, SIZE, SIZE, 3), np.uint8), labels)
    assert np.sum(results["confusion_matrix"]) == 14


def test_training_runs_end_to_end(tmp_path):
    """Made-up images with one colour per class, to check the code, not the accuracy."""
    rng, data = np.random.default_rng(0), {}
    colours = rng.integers(60, 250, (7, 3))
    for split, n in (("train", 140), ("val", 28), ("test", 28)):
        labels = np.arange(n) % 7
        noise = rng.integers(-10, 10, (n, SIZE, SIZE, 3))
        data[f"{split}_images"] = np.clip(colours[labels][:, None, None] + noise, 0, 255).astype(np.uint8)
        data[f"{split}_labels"] = labels[:, None]
    np.savez(tmp_path / "fake.npz", **data)
    cv2.imwrite(str(tmp_path / "one.png"), data["test_images"][0])
    model = str(tmp_path / "m.keras")
    subprocess.run([sys.executable, "train.py", "--epochs", "2", "--data", str(tmp_path / "fake.npz"),
                    "--model", model, "--results", str(tmp_path / "results")], check=True)
    assert (tmp_path / "results" / "confusion_matrix.png").exists()
    subprocess.run([sys.executable, "predict.py", str(tmp_path / "one.png"), "--model", model], check=True)
