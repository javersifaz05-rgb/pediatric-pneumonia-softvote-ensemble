"""Train each backbone for each seed and save its predicted probabilities.

Fixes from the original pipeline:
  * several seeds (config.SEEDS) instead of one;
  * the checkpoint is chosen ONLY on the validation set, using the same
    metric (val_loss) for ModelCheckpoint and EarlyStopping. Phase 2 keeps the
    phase-1 checkpoint unless it actually improves on it;
  * the test set is predicted once, after training, and never used to pick
    anything;
  * test images are also predicted with their borders masked out, to check
    whether the models rely on markers/text near the image edge.

Each (model, seed) run writes predictions/<model>_seed<k>.npz and is skipped
if that file already exists, so a Colab disconnect only loses the current run.

Usage:
  python train.py                       # all models, all seeds
  python train.py --models vgg16 --seeds 0
"""
import argparse
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

import config as C
from models import build_model, unfreeze_top, compile_model


def mask_border(img):
    """Black out a frame of width BORDER_MASK_FRACTION on all four sides."""
    h, w = img.shape[:2]
    mh, mw = int(h * C.BORDER_MASK_FRACTION), int(w * C.BORDER_MASK_FRACTION)
    img = img.copy()
    img[:mh] = 0
    img[h - mh:] = 0
    img[:, :mw] = 0
    img[:, w - mw:] = 0
    return img


def parallel(gen, workers=8):
    """In Keras 3 the image iterators are PyDatasets: let fit/predict load and
    augment batches in several threads (CPU loading was the bottleneck).
    Batch order is preserved, so predictions still line up with filenames."""
    if hasattr(gen, "_workers"):
        gen._workers = workers
        gen._max_queue_size = 16
    return gen


def generators(df, size, seed):
    gens = tuple(parallel(g) for g in _generators(df, size, seed))
    print(f"[loader] parallel workers: {getattr(gens[0], '_workers', 'n/a')}")
    return gens


def _generators(df, size, seed):
    common = dict(directory=C.RAW_DIR, x_col="relpath", y_col="label",
                  classes=C.CLASS_NAMES, class_mode="categorical",
                  target_size=(size, size), batch_size=C.BATCH_SIZE, color_mode="rgb")
    train = ImageDataGenerator(rescale=1.0 / 255, **C.AUGMENTATION).flow_from_dataframe(
        df[df.split == "train"], shuffle=True, seed=seed, **common)
    plain = ImageDataGenerator(rescale=1.0 / 255)
    val = plain.flow_from_dataframe(df[df.split == "val"], shuffle=False, **common)
    test = plain.flow_from_dataframe(df[df.split == "test"], shuffle=False, **common)
    masked = ImageDataGenerator(rescale=1.0 / 255, preprocessing_function=mask_border) \
        .flow_from_dataframe(df[df.split == "test"], shuffle=False, **common)
    # horizontally flipped copies for test-time augmentation (TTA); evaluate.py
    # decides on the validation set whether TTA is used
    flip = ImageDataGenerator(rescale=1.0 / 255, preprocessing_function=np.fliplr)
    val_flip = flip.flow_from_dataframe(df[df.split == "val"], shuffle=False, **common)
    test_flip = flip.flow_from_dataframe(df[df.split == "test"], shuffle=False, **common)
    return train, val, test, masked, val_flip, test_flip


def callbacks(ckpt, log_csv, best_so_far=None):
    return [
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", mode="min",
                                        save_best_only=True, save_weights_only=True,
                                        initial_value_threshold=best_so_far, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.EARLY_STOP_PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", verbose=1, **C.REDUCE_LR),
        keras.callbacks.CSVLogger(log_csv, append=False),
    ]


def run(name, seed, df):
    out_npz = os.path.join(C.PRED_DIR, f"{name}_seed{seed}.npz")
    if os.path.exists(out_npz):
        print(f"[skip] {out_npz} already exists")
        return
    print(f"\n{'=' * 70}\n  {name}  |  seed {seed}\n{'=' * 70}")
    keras.utils.set_random_seed(seed)

    train_gen, val_gen, test_gen, masked_gen, val_flip, test_flip = \
        generators(df, C.IMG_SIZE[name], seed)
    y_idx = train_gen.classes
    cw = compute_class_weight("balanced", classes=np.arange(C.NUM_CLASSES), y=y_idx)
    class_weight = dict(enumerate(cw))
    print("class weights:", {C.CLASS_NAMES[k]: round(v, 3) for k, v in class_weight.items()})

    ckpt = os.path.join(C.CKPT_DIR, f"{name}_seed{seed}.weights.h5")
    log1 = os.path.join(C.RESULT_DIR, "logs", f"{name}_seed{seed}_phase1.csv")
    log2 = os.path.join(C.RESULT_DIR, "logs", f"{name}_seed{seed}_phase2.csv")

    model, backbone = build_model(name)
    compile_model(model, C.LR_FROZEN)
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=C.EPOCHS_FROZEN,
                   class_weight=class_weight, callbacks=callbacks(ckpt, log1))
    best1 = float(np.min(h1.history["val_loss"]))
    model.load_weights(ckpt)

    unfreeze_top(backbone, C.UNFREEZE_LAYERS[name])
    compile_model(model, C.LR_FINETUNE)
    model.fit(train_gen, validation_data=val_gen, epochs=C.EPOCHS_FINETUNE,
              class_weight=class_weight, callbacks=callbacks(ckpt, log2, best_so_far=best1))
    model.load_weights(ckpt)   # best val_loss over both phases

    def predict(gen):
        gen.reset()
        return model.predict(gen, verbose=1)

    np.savez_compressed(
        out_npz,
        val_files=np.array(val_gen.filenames), val_y=val_gen.classes, val_p=predict(val_gen),
        test_files=np.array(test_gen.filenames), test_y=test_gen.classes, test_p=predict(test_gen),
        masked_p=predict(masked_gen),
        val_p_flip=predict(val_flip), test_p_flip=predict(test_flip),
    )
    print(f"[saved] {out_npz}")
    keras.backend.clear_session()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS, choices=C.ALL_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    args = ap.parse_args()

    for d in (C.CKPT_DIR, C.PRED_DIR, os.path.join(C.RESULT_DIR, "logs")):
        os.makedirs(d, exist_ok=True)
    df = pd.read_csv(C.MANIFEST_CSV)

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    for seed in args.seeds:
        for name in args.models:
            run(name, seed, df)


if __name__ == "__main__":
    main()
