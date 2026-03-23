"""
Graphical-Only Parkinson Detection (5-second segments)
======================================================
This script trains only on graphical audio features (no numerical features).
It generates 5-second images and trains transfer-learning CNN models.

What it does:
- Uses only graphical features: mel_spectrogram and/or stft
- Uses only 5-second audio segments
- Trains MobileNetV2 with staged fine-tuning
- Prints final test Accuracy / Precision / Recall / F1

Usage examples:
  python graphical_5s_only.py --run-all
  python graphical_5s_only.py --image-type mel_spectrogram
"""

import os
import random
import argparse
from datetime import datetime

import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "26_29_09_2017_KCL", "26-29_09_2017_KCL")
OUTPUT_DIR = os.path.join(BASE_DIR, "graphics_5s_only")
MODEL_DIR = os.path.join(BASE_DIR, "models_graphical_5s")

CATEGORIES = ["ReadText", "SpontaneousDialogue"]
CLASSES = {"HC": 0, "PD": 1}
LABEL_TO_NAME = {0: "HC", 1: "PD"}

SR = 22050
SEGMENT_SECONDS = 5
SEGMENT_SAMPLES = SR * SEGMENT_SECONDS
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42


# -----------------------------------------------------------------------------
# Utility
# -----------------------------------------------------------------------------
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def collect_audio_files():
    files = []
    for category in CATEGORIES:
        category_path = os.path.join(DATASET_DIR, category)
        if not os.path.isdir(category_path):
            continue
        for class_name, label in CLASSES.items():
            class_dir = os.path.join(category_path, class_name)
            if not os.path.isdir(class_dir):
                continue
            for name in os.listdir(class_dir):
                if name.lower().endswith(".wav"):
                    files.append((os.path.join(class_dir, name), label))
    return files


def load_audio(path, sr=SR):
    try:
        y, _ = librosa.load(path, sr=sr, mono=True)
        return y
    except Exception:
        return None


def split_into_5s(y):
    if y is None or len(y) < SEGMENT_SAMPLES:
        return []
    n_segments = len(y) // SEGMENT_SAMPLES
    return [y[i * SEGMENT_SAMPLES:(i + 1) * SEGMENT_SAMPLES] for i in range(n_segments)]


def save_mel_spectrogram(y, save_path):
    fig = plt.figure(figsize=(2.24, 2.24), dpi=100)
    try:
        mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        librosa.display.specshow(mel_db, sr=SR, x_axis=None, y_axis=None, cmap="magma")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
        return True
    except Exception:
        return False
    finally:
        plt.close(fig)


def save_stft(y, save_path):
    fig = plt.figure(figsize=(2.24, 2.24), dpi=100)
    try:
        stft = librosa.stft(y)
        stft_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        librosa.display.specshow(stft_db, sr=SR, x_axis=None, y_axis=None, cmap="magma")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
        return True
    except Exception:
        return False
    finally:
        plt.close(fig)


def generate_graphical_dataset(image_type="mel_spectrogram", max_segments_per_file=8):
    if image_type not in {"mel_spectrogram", "stft"}:
        raise ValueError("image_type must be 'mel_spectrogram' or 'stft'")

    out_type_dir = os.path.join(OUTPUT_DIR, image_type)
    for class_name in CLASSES.keys():
        os.makedirs(os.path.join(out_type_dir, class_name), exist_ok=True)

    create_fn = save_mel_spectrogram if image_type == "mel_spectrogram" else save_stft

    files = collect_audio_files()
    if not files:
        return []

    manifest = []
    for wav_path, label in files:
        y = load_audio(wav_path)
        segments = split_into_5s(y)
        if not segments:
            continue

        base = os.path.splitext(os.path.basename(wav_path))[0]
        class_name = LABEL_TO_NAME[label]

        for i, segment in enumerate(segments[:max_segments_per_file]):
            out_name = f"{base}_seg{i}.png"
            out_path = os.path.join(out_type_dir, class_name, out_name)
            ok = create_fn(segment, out_path)
            if ok:
                manifest.append(
                    {
                        "img_path": out_path,
                        "label": label,
                    }
                )

    return manifest


def build_model(input_shape=(224, 224, 3)):
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    base.trainable = False

    model = Sequential(
        [
            Input(shape=input_shape),
            base,
            GlobalAveragePooling2D(),
            Dropout(0.35),
            Dense(256, activation="relu"),
            Dropout(0.25),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
    )

    return model, base


def make_generators(train_paths, train_labels, val_paths, val_labels, test_paths, test_labels):
    train_df = {
        "filename": train_paths,
        "class": [str(x) for x in train_labels],
    }
    val_df = {
        "filename": val_paths,
        "class": [str(x) for x in val_labels],
    }
    test_df = {
        "filename": test_paths,
        "class": [str(x) for x in test_labels],
    }

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=8,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.10,
        brightness_range=(0.9, 1.1),
    )

    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    # Pandas-like dict input is accepted via dataframe parameter when keys match columns.
    import pandas as pd
    train_pd = pd.DataFrame(train_df)
    val_pd = pd.DataFrame(val_df)
    test_pd = pd.DataFrame(test_df)

    train_gen = train_datagen.flow_from_dataframe(
        train_pd,
        x_col="filename",
        y_col="class",
        target_size=IMG_SIZE,
        class_mode="binary",
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )

    val_gen = eval_datagen.flow_from_dataframe(
        val_pd,
        x_col="filename",
        y_col="class",
        target_size=IMG_SIZE,
        class_mode="binary",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_gen = eval_datagen.flow_from_dataframe(
        test_pd,
        x_col="filename",
        y_col="class",
        target_size=IMG_SIZE,
        class_mode="binary",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_gen, val_gen, test_gen


def evaluate_predictions(model, test_gen):
    probs = model.predict(test_gen, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    true = test_gen.classes

    acc = accuracy_score(true, preds)
    prec = precision_score(true, preds, zero_division=0)
    rec = recall_score(true, preds, zero_division=0)
    f1 = f1_score(true, preds, zero_division=0)
    cm = confusion_matrix(true, preds)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "cm": cm,
    }


def train_graphical_pipeline(image_type="mel_spectrogram", max_segments_per_file=8):
    print("\n" + "=" * 80)
    print(f"Graphical-only training ({image_type}, 5-second segments)")
    print("=" * 80)

    manifest = generate_graphical_dataset(
        image_type=image_type,
        max_segments_per_file=max_segments_per_file,
    )

    if len(manifest) < 40:
        print(f"Not enough images generated ({len(manifest)}).")
        return None

    paths = [m["img_path"] for m in manifest]
    labels = np.array([m["label"] for m in manifest])

    # Stratified split: 70 train / 15 val / 15 test.
    x_temp, x_test, y_temp, y_test = train_test_split(
        paths,
        labels,
        test_size=0.15,
        random_state=SEED,
        stratify=labels,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_temp,
        y_temp,
        test_size=0.1765,
        random_state=SEED,
        stratify=y_temp,
    )

    train_gen, val_gen, test_gen = make_generators(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    )

    classes = np.unique(y_train)
    class_weights_values = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, class_weights_values)}

    model, base = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

    ckpt_path = os.path.join(MODEL_DIR, f"best_{image_type}.keras")

    callbacks_head = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
    ]

    print("Stage 1: Training classification head...")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=15,
        callbacks=callbacks_head,
        class_weight=class_weights,
        verbose=1,
    )

    print("Stage 2: Fine-tuning top layers...")
    base.trainable = True
    fine_tune_from = int(len(base.layers) * 0.7)
    for layer in base.layers[:fine_tune_from]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
    )

    callbacks_ft = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
    ]

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=20,
        callbacks=callbacks_ft,
        class_weight=class_weights,
        verbose=1,
    )

    if os.path.exists(ckpt_path):
        model = tf.keras.models.load_model(ckpt_path)

    metrics = evaluate_predictions(model, test_gen)

    final_path = os.path.join(MODEL_DIR, f"final_{image_type}.keras")
    model.save(final_path)

    print("\nResults")
    print("-" * 80)
    print(f"Image Type : {image_type}")
    print(f"Samples    : train={len(x_train)}, val={len(x_val)}, test={len(x_test)}")
    print(f"Accuracy   : {metrics['accuracy']:.4f}")
    print(f"Precision  : {metrics['precision']:.4f}")
    print(f"Recall     : {metrics['recall']:.4f}")
    print(f"F1         : {metrics['f1']:.4f}")
    print(f"Confusion Matrix:\n{metrics['cm']}")
    print(f"Saved model: {final_path}")

    return {
        "image_type": image_type,
        **metrics,
        "model_path": final_path,
    }


def main():
    set_seed(SEED)
    ensure_dirs()

    parser = argparse.ArgumentParser(description="Graphical-only 5-second Parkinson detector")
    parser.add_argument(
        "--image-type",
        type=str,
        default="mel_spectrogram",
        choices=["mel_spectrogram", "stft"],
        help="Which graphical feature image to train on",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Train both mel_spectrogram and stft, then report best",
    )
    parser.add_argument(
        "--max-segments-per-file",
        type=int,
        default=8,
        help="Maximum number of 5-second segments to use from each audio file",
    )

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("GRAPHICAL-ONLY PIPELINE (5-SECOND SEGMENTS)")
    print("No numerical features are used in this script.")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    if args.run_all:
        results = []
        for img_type in ["mel_spectrogram", "stft"]:
            res = train_graphical_pipeline(
                image_type=img_type,
                max_segments_per_file=args.max_segments_per_file,
            )
            if res is not None:
                results.append(res)

        if not results:
            print("No successful runs.")
            return

        best = sorted(results, key=lambda r: (r["accuracy"], r["f1"]), reverse=True)[0]
        print("\n" + "=" * 80)
        print("BEST GRAPHICAL CONFIGURATION")
        print("=" * 80)
        print(f"Best Image Type: {best['image_type']}")
        print(f"Best Accuracy  : {best['accuracy']:.4f}")
        print(f"Best F1        : {best['f1']:.4f}")
        print(f"Model Path     : {best['model_path']}")
    else:
        train_graphical_pipeline(
            image_type=args.image_type,
            max_segments_per_file=args.max_segments_per_file,
        )


if __name__ == "__main__":
    main()
