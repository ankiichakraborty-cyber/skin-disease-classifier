"""Save the trained model, test samples and scores for a browser demo."""
import argparse
import base64
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper

from preprocess import SIZE, preprocess
from train import CLASSES, DATA


def to_onnx(model):
    """Rebuild the trained network as ONNX. Augmentation and dropout only matter in training."""
    nodes, weights, last = [], [], "image"

    def const(name, value):
        weights.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def add(op, inputs, **attrs):
        nonlocal last
        last = f"{op.lower()}_{len(nodes)}"
        nodes.append(helper.make_node(op, inputs, [last], **attrs))

    for layer in model.layers:
        kind, name = type(layer).__name__, layer.name
        if kind == "Rescaling":
            add("Mul", [last, const(name, np.float32(layer.scale))])
        elif kind == "Conv2D":
            kernel = layer.get_weights()[0].transpose(3, 2, 0, 1)
            add("Conv", [last, const(name, kernel)], pads=[1, 1, 1, 1])
        elif kind == "BatchNormalization":
            parts = zip(("gamma", "beta", "mean", "var"), layer.get_weights())
            inputs = [last] + [const(f"{name}_{part}", w) for part, w in parts]
            add("BatchNormalization", inputs, epsilon=float(layer.epsilon))
        elif kind == "ReLU":
            add("Relu", [last])
        elif kind == "MaxPooling2D":
            add("MaxPool", [last], kernel_shape=[2, 2], strides=[2, 2])
        elif kind == "GlobalAveragePooling2D":
            add("GlobalAveragePool", [last])
            add("Flatten", [last])
        elif kind == "Dense":
            kernel, bias = layer.get_weights()
            add("Gemm", [last, const(f"{name}_w", kernel), const(f"{name}_b", bias)])
            add("Softmax", [last], axis=1)
        elif kind != "InputLayer" and kind != "Dropout" and not kind.startswith("Random"):
            raise ValueError(f"Cannot export a {kind} layer")
    graph = helper.make_graph(
        nodes, "skin",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [None, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info(last, TensorProto.FLOAT, [None, len(CLASSES)])],
        weights,
    )
    result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(result)
    return result


def png(image):
    _, data = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def pick_samples(images, labels, per_class, seed=7):
    """Choose test images at random, so the demo is not only the easy ones."""
    rng, chosen = np.random.default_rng(seed), []
    for c in range(len(CLASSES)):
        found = np.flatnonzero(labels == c)
        chosen.extend(rng.choice(found, min(per_class, len(found)), replace=False))
    return [int(i) for i in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model.keras")
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="web")
    parser.add_argument("--per-class", type=int, default=4)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    model = tf.keras.models.load_model(args.model)
    onnx.save(to_onnx(model), str(out / "skin.onnx"))
    with np.load(args.data) as f:
        images, labels = f["test_images"], f["test_labels"].flatten().astype(int)
    samples = []
    for i in pick_samples(images, labels, args.per_class):
        clean = preprocess(images[i])
        probs = model.predict(clean[None], verbose=0)[0]
        samples.append({
            "index": i, "label": int(labels[i]), "original": png(images[i]), "clean": png(clean),
            "expected": [round(float(p), 4) for p in probs],
        })
    (out / "samples.json").write_text(json.dumps({"classes": CLASSES, "samples": samples}))
    for name in ("metrics.json", "confusion_matrix.png"):
        shutil.copy(Path(args.results) / name, out / name)
    shutil.make_archive("skin-results", "zip", out)
    print(f"Saved {len(samples)} samples and the model to skin-results.zip")


if __name__ == "__main__":
    main()
