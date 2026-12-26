"""Classify one skin image with a trained model."""
import argparse

import cv2
import tensorflow as tf

from preprocess import preprocess
from train import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", default="model.keras")
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read {args.image}")
    clean = preprocess(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    probs = tf.keras.models.load_model(args.model).predict(clean[None], verbose=0)[0]
    for i in probs.argsort()[::-1][:3]:
        print(f"{CLASSES[i]}: {probs[i]:.1%}")
    print("This is a learning project, not a medical diagnosis.")


if __name__ == "__main__":
    main()
