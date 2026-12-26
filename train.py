"""Train and evaluate a CNN on DermaMNIST (seven kinds of skin lesion)."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers

from preprocess import SIZE, preprocess

CLASSES = [
    "actinic keratosis",
    "basal cell carcinoma",
    "benign keratosis",
    "dermatofibroma",
    "melanoma",
    "melanocytic nevus",
    "vascular lesion",
]
URL = "https://zenodo.org/records/10519652/files/dermamnist_64.npz?download=1"
MD5 = "b70a2f5635c6199aeaa28c31d7202e1f"
DATA = Path("data/dermamnist_64.npz")


def download():
    if not DATA.exists():
        print("Downloading DermaMNIST ...")
        DATA.parent.mkdir(exist_ok=True)
        part = DATA.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        if hashlib.md5(part.read_bytes()).hexdigest() != MD5:
            part.unlink()
            raise RuntimeError("The download did not match its checksum")
        part.rename(DATA)
    return DATA


def load(path):
    """Return {split: (images, labels)} with every image preprocessed."""
    with np.load(path) as f:
        return {
            split: (
                np.stack([preprocess(image) for image in f[f"{split}_images"]]),
                f[f"{split}_labels"].flatten().astype(int),
            )
            for split in ("train", "val", "test")
        }


def build_model():
    inputs = layers.Input((SIZE, SIZE, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    # Augmentation: skin lesions have no fixed "up", so flips and rotations are safe.
    x = layers.RandomFlip("horizontal_and_vertical")(x)
    x = layers.RandomRotation(0.2, fill_mode="reflect")(x)
    x = layers.RandomZoom(0.1, fill_mode="reflect")(x)
    x = layers.RandomContrast(0.1)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def class_weights(labels):
    """Weight rare classes up. The square root keeps the weights from being extreme."""
    present = np.unique(labels)
    weights = compute_class_weight("balanced", classes=present, y=labels)
    return {int(c): float(np.sqrt(w)) for c, w in zip(present, weights)}


def evaluate(model, images, labels):
    predicted = model.predict(images, verbose=0).argmax(axis=1)
    every = range(len(CLASSES))
    recall = recall_score(labels, predicted, labels=every, average=None, zero_division=0)
    return {
        "test_images": len(labels),
        "accuracy": float((predicted == labels).mean()),
        "always_guess_most_common": float(np.bincount(labels).max() / len(labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "recall": {name: float(r) for name, r in zip(CLASSES, recall)},
        "confusion_matrix": confusion_matrix(labels, predicted, labels=every).tolist(),
    }


def save_results(results, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2))
    matrix = np.array(results["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Test set confusion matrix")
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, n, ha="center", va="center")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--data", help="use this .npz file instead of downloading")
    parser.add_argument("--model", default="model.keras")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    data = load(args.data or download())
    model = build_model()
    model.fit(
        *data["train"],
        validation_data=data["val"],
        epochs=args.epochs,
        batch_size=args.batch,
        class_weight=class_weights(data["train"][1]),
        callbacks=[
            tf.keras.callbacks.EarlyStopping("val_loss", patience=12, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=5),
        ],
        verbose=2,
    )
    model.save(args.model)
    results = evaluate(model, *data["test"])
    save_results(results, Path(args.results))
    print(json.dumps({k: v for k, v in results.items() if k != "confusion_matrix"}, indent=2))


if __name__ == "__main__":
    main()
