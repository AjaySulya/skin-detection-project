"""
=============================================================================
predict.py — Inference Script
=============================================================================
Skin Abnormality Detection  |  Single-image or batch prediction

Usage examples
--------------
  # Predict on a single image file:
  python predict.py --image path/to/lesion.jpg

  # Predict on every image inside a folder:
  python predict.py --folder path/to/images/

  # Run a self-contained demo using a synthetic test image:
  python predict.py --demo

  # Load a previously trained model:
  python predict.py --demo --model model/model.h5

Output (per image)
------------------
  {
    "file":             "lesion.jpg",
    "predicted_class":  "Melanoma",
    "class_abbr":       "mel",
    "confidence":       0.8731,
    "risk_level":       "HIGH RISK (Abnormal)",
    "top3": [
      {"class": "Melanoma",          "prob": 0.8731},
      {"class": "Basal Cell Carc.",  "prob": 0.0812},
      {"class": "Actinic Keratoses", "prob": 0.0231}
    ]
  }
=============================================================================
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow import keras

from utils import (
    CLASSES, CLASS_ABBR, NUM_CLASSES,
    normalize, generate_synthetic_dataset,
    risk_label,
)

IMG_SIZE    = 224
MODEL_PATH  = "model/model.h5"
SUPPORTED   = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_model(path: str) -> keras.Model:
    """Load saved Keras model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at '{path}'.\n"
            f"Run  python train.py  first to generate it.")
    model = keras.models.load_model(path)
    print(f"  Model loaded from  {path}")
    return model


def build_demo_model() -> keras.Model:
    """
    Build and partially train a tiny model for demo purposes
    when no saved model exists.
    """
    from train import build_model, train, CFG
    from utils import generate_synthetic_dataset, split_dataset

    print("  No saved model found — training a quick demo model …")
    X, y  = generate_synthetic_dataset(n_samples=600)
    splits = split_dataset(X, y)
    model  = build_model()
    # 3 fast epochs just to get meaningful weights
    from utils import normalize as norm, to_categorical as ohe, compute_class_weights as cw
    model.fit(
        norm(splits["X_train"]),
        ohe(splits["y_train"]),
        validation_data=(norm(splits["X_val"]), ohe(splits["y_val"])),
        epochs=3, batch_size=32,
        class_weight=cw(splits["y_train"]),
        verbose=1)
    os.makedirs("model", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"  Demo model saved → {MODEL_PATH}\n")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def load_image_from_file(path: str) -> np.ndarray:
    """
    Load an image from disk and prepare it for inference.

    Steps
    -----
    1. Read file with Pillow (handles JPEG / PNG / BMP / TIFF)
    2. Convert to RGB  (removes alpha channel if present)
    3. Resize to 224 × 224  (bilinear interpolation)
    4. Cast to float32, scale to [0, 1]

    Returns
    -------
    np.ndarray of shape (224, 224, 3) with dtype float32, values in [0, 1]
    """
    from PIL import Image
    img = Image.open(path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0


def preprocess_for_model(img: np.ndarray) -> np.ndarray:
    """
    Normalise [0,1] → [-1,1]  and add batch dimension.
    Returns shape (1, 224, 224, 3).
    """
    return normalize(img)[np.newaxis]


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def predict_image(model: keras.Model,
                  img: np.ndarray,
                  filename: str = "image") -> dict:
    """
    Run inference on a single 224×224 RGB image.

    Args
    ----
    model    : trained Keras model
    img      : float32 array (224,224,3) in [0,1]
    filename : label for the result dict

    Returns
    -------
    dict with predicted_class, confidence, risk_level, top3 probabilities
    """
    probs    = model.predict(preprocess_for_model(img), verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    top3 = sorted(
        [{"class": CLASSES[i], "abbr": CLASS_ABBR[i], "prob": float(probs[i])}
         for i in range(NUM_CLASSES)],
        key=lambda x: x["prob"], reverse=True)[:3]

    return {
        "file":            filename,
        "predicted_class": CLASSES[pred_idx],
        "class_abbr":      CLASS_ABBR[pred_idx],
        "confidence":      round(float(probs[pred_idx]), 4),
        "risk_level":      risk_label(pred_idx),
        "top3":            top3,
        "all_probs":       {CLASS_ABBR[i]: round(float(probs[i]), 4)
                            for i in range(NUM_CLASSES)},
    }


def print_result(r: dict):
    """Pretty-print a single prediction result to stdout."""
    sep   = "─" * 50
    risk  = r["risk_level"]
    color = "\033[91m" if "HIGH" in risk else "\033[92m"   # red / green
    reset = "\033[0m"

    print(f"\n{sep}")
    print(f"  File       : {r['file']}")
    print(f"  Prediction : {r['predicted_class']}  ({r['class_abbr']})")
    print(f"  Confidence : {r['confidence']*100:.2f}%")
    print(f"  Risk Level : {color}{risk}{reset}")
    print(f"  Top-3 Probabilities:")
    for t in r["top3"]:
        bar = "█" * int(t["prob"] * 30)
        print(f"    {t['abbr']:6s}  {t['prob']*100:5.1f}%  {bar}")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# DEMO MODE
# ─────────────────────────────────────────────────────────────────────────────

def run_demo(model: keras.Model):
    """
    Generate 6 synthetic test images (one per 'risk' category mix),
    run predictions, and print results.
    """
    print("\n  ── Demo Mode ── predicting on 6 synthetic lesion images\n")
    X, y = generate_synthetic_dataset(n_samples=200, seed=1234)

    # pick one sample from each class
    for cls_idx in range(min(6, NUM_CLASSES)):
        idxs = np.where(y == cls_idx)[0]
        if len(idxs) == 0:
            continue
        img    = X[idxs[0]]
        result = predict_image(model, img,
                               filename=f"synthetic_{CLASS_ABBR[cls_idx]}.png")
        print_result(result)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Skin Abnormality Detector — Inference Script")
    parser.add_argument('--image',  type=str, default=None,
                        help="Path to a single image file")
    parser.add_argument('--folder', type=str, default=None,
                        help="Folder containing images to predict")
    parser.add_argument('--demo',   action='store_true',
                        help="Run demo on synthetic images (no real image needed)")
    parser.add_argument('--model',  type=str, default=MODEL_PATH,
                        help=f"Path to saved model  [default: {MODEL_PATH}]")
    parser.add_argument('--out',    type=str, default=None,
                        help="(optional) JSON file to save predictions")
    args = parser.parse_args()

    # ── load or build model ───────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"  Skin Abnormality Detector — Predict")
    print(f"{'='*50}")

    if os.path.exists(args.model):
        model = load_model(args.model)
    else:
        model = build_demo_model()

    results = []

    # ── demo ──────────────────────────────────────────────────────────────
    if args.demo or (args.image is None and args.folder is None):
        run_demo(model)
        return

    # ── single image ──────────────────────────────────────────────────────
    if args.image:
        print(f"\n  Predicting: {args.image}")
        img = load_image_from_file(args.image)
        r   = predict_image(model, img, filename=Path(args.image).name)
        print_result(r)
        results.append(r)

    # ── folder batch ──────────────────────────────────────────────────────
    if args.folder:
        folder = Path(args.folder)
        files  = [p for p in folder.iterdir()
                  if p.suffix.lower() in SUPPORTED]
        print(f"\n  Found {len(files)} image(s) in '{args.folder}'")
        for fp in sorted(files):
            img = load_image_from_file(str(fp))
            r   = predict_image(model, img, filename=fp.name)
            print_result(r)
            results.append(r)

    # ── save JSON ─────────────────────────────────────────────────────────
    if args.out and results:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n  Predictions saved → {args.out}")

    print()


if __name__ == "__main__":
    main()