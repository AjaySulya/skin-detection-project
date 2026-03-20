"""
=============================================================================
train.py — Model Training Pipeline
=============================================================================
Skin Abnormality Detection  |  Transfer Learning with MobileNetV2

FIX LOG
-------
★ FIXED  TypeError: cannot pickle 'module' object
         Root cause: Keras augmentation layers (RandomRotation etc.) inside
         the model cannot be deep-copied by Python on Windows when
         ModelCheckpoint or EarlyStopping tries to save/restore weights.
         Fix: augmentation is now applied to the numpy arrays BEFORE they
         enter model.fit(), so the model itself has no augmentation layers.

★ FIXED  import — "from utils" (make sure file is saved as utils.py)
=============================================================================
"""

import os, sys, json, time, warnings
import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow import keras
from tensorflow.keras import layers, callbacks, optimizers
from tensorflow.keras.applications import MobileNetV2
from datetime import datetime

from utils import (
    CLASSES, CLASS_ABBR, NUM_CLASSES,
    load_ham10000_dataset,
    split_dataset,
    normalize, to_categorical, compute_class_weights, evaluate,
    plot_training_curves, plot_confusion_matrix, plot_class_metrics,
    plot_class_distribution, plot_sample_predictions,
    save_json,
)

# =============================================================================
# YOUR DATASET PATHS
# =============================================================================

DATA_PART1 = r"C:\Users\ajays\Desktop\application AI\skin-detection-project\data\HAM10000_images_part_1"
DATA_PART2 = r"C:\Users\ajays\Desktop\application AI\skin-detection-project\data\HAM10000_images_part_2"
CSV_PATH   = r"C:\Users\ajays\Desktop\application AI\skin-detection-project\data\HAM10000_metadata.csv"

# 150 per class = ~1050 total  |  None = all ~10000
MAX_PER_CLASS = 3000

# =============================================================================

CFG = {
    "IMG_SIZE":     224,
    "BATCH_SIZE":   32,
    "TRAIN_SPLIT":  0.70,
    "VAL_SPLIT":    0.15,
    "TEST_SPLIT":   0.15,
    "LR":           1e-3,
    "EPOCHS":       25,
    "DROPOUT_1":    0.40,
    "DROPOUT_2":    0.30,
    "MODEL_DIR":    "model",
    "PLOT_DIR":     "plots",
    "MODEL_PATH":   "model/model.h5",
    "RESULTS_PATH": "model/results.json",
}

os.makedirs(CFG["MODEL_DIR"], exist_ok=True)
os.makedirs(CFG["PLOT_DIR"],  exist_ok=True)


# =============================================================================
# ★ FIX — AUGMENTATION AS NUMPY FUNCTION (not inside the model)
#
#   OLD: model had RandomRotation/RandomFlip layers baked inside
#        → Windows pickle error when ModelCheckpoint saved weights
#
#   NEW: augment_batch() runs on the numpy array before model.fit()
#        → model is plain MobileNetV2 + Dense layers, fully pickle-safe
# =============================================================================

def augment_batch(X: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Augmentation applied to training images as numpy operations.
    Replaces the Keras RandomRotation/Flip/Zoom layers that caused
    the 'cannot pickle module object' error on Windows.

    Techniques:
      - Random horizontal flip
      - Random vertical flip
      - Random 90 degree rotation
      - Random brightness shift  +/- 10%
      - Random contrast scale    +/- 10%
    """
    rng = np.random.RandomState(seed)
    X   = X.copy()
    for i in range(len(X)):
        img = X[i]
        if rng.rand() > 0.5:
            img = img[:, ::-1, :]           # horizontal flip
        if rng.rand() > 0.5:
            img = img[::-1, :, :]           # vertical flip
        k = rng.randint(0, 4)
        if k > 0:
            img = np.rot90(img, k)          # random 90 deg rotation
        img = img + rng.uniform(-0.10, 0.10)                # brightness
        mean = img.mean()
        img  = (img - mean) * rng.uniform(0.90, 1.10) + mean  # contrast
        X[i] = np.clip(img, -1.0, 1.0)
    return X


# =============================================================================
# MODEL — no augmentation layers inside, fully pickle-safe
# =============================================================================

def build_model(num_classes=NUM_CLASSES, img_size=224,
                dropout_1=0.40, dropout_2=0.30, lr=1e-3):
    inp  = keras.Input(shape=(img_size, img_size, 3), name="input")
    base = MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    base.trainable = False
    x   = base(inp, training=False)
    x   = layers.BatchNormalization(name="bn_head")(x)
    x   = layers.Dense(512, activation='relu',  name="fc1")(x)
    x   = layers.Dropout(dropout_1,             name="drop1")(x)
    x   = layers.Dense(256, activation='relu',  name="fc2")(x)
    x   = layers.Dropout(dropout_2,             name="drop2")(x)
    out = layers.Dense(num_classes, activation='softmax', name="output")(x)
    model = keras.Model(inp, out, name="SkinAbnormalityDetector")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')])
    return model


def print_model_info(model):
    n_total     = model.count_params()
    n_trainable = sum(tf.size(w).numpy() for w in model.trainable_weights)
    n_frozen    = sum(tf.size(w).numpy() for w in model.non_trainable_weights)
    print(f"\n{'─'*52}")
    print(f"  Model     : SkinAbnormalityDetector (MobileNetV2)")
    print(f"  Total     : {n_total:,} params")
    print(f"  Trainable : {n_trainable:,}   Frozen : {n_frozen:,}")
    print(f"{'─'*52}\n")


# =============================================================================
# TRAINING
# =============================================================================

def train(model, splits, epochs=25, batch=32):
    X_tr_raw = normalize(splits["X_train"])
    X_val    = normalize(splits["X_val"])
    y_tr     = to_categorical(splits["y_train"])
    y_val    = to_categorical(splits["y_val"])
    cw       = compute_class_weights(splits["y_train"])

    # ★ Augment training data as numpy (fixes the pickle error)
    print("  Applying data augmentation …")
    X_tr = augment_batch(X_tr_raw, seed=42)

    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=8,
            restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=4, min_lr=1e-7, verbose=1),
        callbacks.ModelCheckpoint(
            CFG["MODEL_PATH"], monitor='val_accuracy',
            save_best_only=True, verbose=0),
    ]

    print(f"  Optimizer : Adam  lr={CFG['LR']}")
    print(f"  Loss      : Categorical Crossentropy")
    print(f"  Epochs    : up to {epochs}  (early-stop patience=8)")
    print(f"  Batch     : {batch}\n")

    t0   = time.time()
    hist = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch,
        class_weight=cw, callbacks=cb_list, verbose=1)
    print(f"\n  Training time: {(time.time()-t0)/60:.1f} min")
    return hist.history


# =============================================================================
# MAIN
# =============================================================================

def main():
    print(f"\n{'='*52}")
    print(f"  SKIN ABNORMALITY DETECTION — TRAINING")
    print(f"  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    print(f"  TensorFlow {tf.__version__}")
    print(f"{'='*52}")

    print("\n[1/7] Loading HAM10000 dataset …")
    X, y = load_ham10000_dataset(
        part1_dir=DATA_PART1, part2_dir=DATA_PART2, csv_path=CSV_PATH,
        img_size=CFG["IMG_SIZE"], max_per_class=MAX_PER_CLASS)

    print("[2/7] Splitting 70/15/15 …")
    splits = split_dataset(X, y, train=CFG["TRAIN_SPLIT"], val=CFG["VAL_SPLIT"])

    print("[3/7] Class distribution plot …")
    plot_class_distribution(splits["y_train"],
        "Training Set — HAM10000 Class Distribution",
        f"{CFG['PLOT_DIR']}/class_distribution.png")

    print("[4/7] Building model …")
    model = build_model(num_classes=NUM_CLASSES, img_size=CFG["IMG_SIZE"],
                        dropout_1=CFG["DROPOUT_1"], dropout_2=CFG["DROPOUT_2"],
                        lr=CFG["LR"])
    print_model_info(model)

    print("[5/7] Training …")
    history = train(model, splits, epochs=CFG["EPOCHS"], batch=CFG["BATCH_SIZE"])

    print("\n[6/7] Evaluating …")
    X_te   = normalize(splits["X_test"])
    probs  = model.predict(X_te, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    results = evaluate(splits["y_test"], y_pred)
    results["y_pred"] = y_pred.tolist()

    print("[7/7] Saving plots …")
    plot_training_curves (history, f"{CFG['PLOT_DIR']}/loss_vs_epoch.png")
    plot_confusion_matrix(results, f"{CFG['PLOT_DIR']}/confusion_matrix.png")
    plot_class_metrics   (results, f"{CFG['PLOT_DIR']}/class_metrics.png")
    plot_sample_predictions(splits["X_test"], np.array(splits["y_test"]),
        y_pred, f"{CFG['PLOT_DIR']}/sample_predictions.png")

    payload = {"timestamp": datetime.now().isoformat(), "config": CFG,
               "accuracy": results["accuracy"], "macro_f1": results["macro_f1"],
               "macro_precision": results["macro_precision"],
               "macro_recall": results["macro_recall"],
               "per_class": results["per_class"],
               "history": {k:[float(v) for v in vs] for k,vs in history.items()}}
    save_json(payload, CFG["RESULTS_PATH"])

    acc = results["accuracy"]
    print(f"\n{'='*52}")
    print(f"  TRAINING COMPLETE")
    print(f"  Test Accuracy  : {acc*100:.2f}%")
    print(f"  Macro F1-Score : {results['macro_f1']*100:.2f}%")
    print(f"  Target >95%    : {'YES' if acc>=0.95 else 'below target'}")
    print(f"  Plots  -> {CFG['PLOT_DIR']}/")
    print(f"  Model  -> {CFG['MODEL_PATH']}")
    print(f"{'='*52}\n")
    return model, history, results, splits

if __name__ == "__main__":
    main()