"""Grad-CAM for all four models and their average, on randomly drawn test images.

Fixes from the original figure (VGG16 only, first image of each class):
  * images are drawn at random with a fixed seed, several per class;
  * maps are shown for every member and for the ensemble (mean of the four
    maps, each resized to 224 x 224), with the ensemble's prediction;
  * a "border share" number is printed: the fraction of Grad-CAM mass that
    falls in the outer frame (same frame as the masking check). A high share
    means the model looks at image edges/markers rather than the lungs.

Usage:  python gradcam_ensemble.py --seed 0 --per-class 4
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

import config as C
from models import build_model, gradcam

PRETTY = {"vgg16": "VGG16", "resnet50": "ResNet50",
          "densenet121": "DenseNet121", "xception": "Xception"}
VIEW = 224


def load_image(relpath, size):
    img = keras.utils.load_img(os.path.join(C.RAW_DIR, relpath), target_size=(size, size))
    return keras.utils.img_to_array(img)[None] / 255.0


def border_share(cam):
    h, w = cam.shape
    mh, mw = int(h * C.BORDER_MASK_FRACTION), int(w * C.BORDER_MASK_FRACTION)
    inner = cam[mh:h - mh, mw:w - mw].sum()
    return float(1 - inner / (cam.sum() + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--all-test", type=int, default=1,
                    help="also compute border share for every test image (1/0)")
    args = ap.parse_args()

    df = pd.read_csv(C.MANIFEST_CSV)
    test = df[df.split == "test"]
    picks = pd.concat([test[test.label == c].sample(args.per_class, random_state=C.SPLIT_SEED)
                       for c in C.CLASS_NAMES])

    models = {}
    for name in C.MODELS:
        m, _ = build_model(name)
        m.load_weights(os.path.join(C.CKPT_DIR, f"{name}_seed{args.seed}.weights.h5"))
        models[name] = m

    cols = len(C.MODELS) + 2
    fig, axes = plt.subplots(len(picks), cols, figsize=(2.2 * cols, 2.2 * len(picks)))
    shares = []
    for r, (_, row) in enumerate(picks.iterrows()):
        probs, cams = [], []
        for name, m in models.items():
            x = load_image(row.relpath, C.IMG_SIZE[name])
            probs.append(m.predict(x, verbose=0)[0])
        ens = np.mean(probs, 0)
        cls = int(ens.argmax())
        for name, m in models.items():
            x = load_image(row.relpath, C.IMG_SIZE[name])
            cam = gradcam(m, name, x, cls)
            cams.append(tf.image.resize(cam[..., None], (VIEW, VIEW)).numpy()[..., 0])
        ens_cam = np.mean(cams, 0)
        base = load_image(row.relpath, VIEW)[0]

        axes[r, 0].imshow(base)
        axes[r, 0].set_title(f"true {row.label}", fontsize=7)
        for c, (name, cam) in enumerate(zip(C.MODELS, cams), start=1):
            axes[r, c].imshow(base)
            axes[r, c].imshow(cam, cmap="jet", alpha=0.45)
            axes[r, c].set_title(PRETTY[name], fontsize=7)
        axes[r, -1].imshow(base)
        axes[r, -1].imshow(ens_cam, cmap="jet", alpha=0.45)
        axes[r, -1].set_title(f"Ensemble: {C.CLASS_NAMES[cls]} {ens[cls]:.2f}", fontsize=7)
        for a in axes[r]:
            a.axis("off")
        shares.append(dict(file=row.filename, true=row.label, pred=C.CLASS_NAMES[cls],
                           prob=float(ens[cls]), ensemble_border_share=border_share(ens_cam),
                           **{f"{n}_border_share": border_share(cm) for n, cm in zip(C.MODELS, cams)}))

    os.makedirs(C.RESULT_DIR, exist_ok=True)
    fig.tight_layout()
    out = os.path.join(C.RESULT_DIR, f"fig_gradcam_seed{args.seed}.png")
    fig.savefig(out, dpi=200)
    sh = pd.DataFrame(shares)
    sh.to_csv(os.path.join(C.RESULT_DIR, f"gradcam_border_share_seed{args.seed}.csv"), index=False)
    frame_area = 1 - (1 - 2 * C.BORDER_MASK_FRACTION) ** 2
    print(sh.round(3).to_string(index=False))
    print(f"\nThe border frame is {frame_area:.0%} of the image area. A mean border share well "
          f"above that means attention is concentrated at the edges.")
    print(f"Mean ensemble border share (figure images): {sh.ensemble_border_share.mean():.3f}")
    print(f"Figure: {out}")

    if args.all_test:
        rows = []
        for i, (_, row) in enumerate(test.iterrows()):
            xs = {n: load_image(row.relpath, C.IMG_SIZE[n]) for n in models}
            ens = np.mean([m.predict(xs[n], verbose=0)[0] for n, m in models.items()], 0)
            cls = int(ens.argmax())
            cams = [tf.image.resize(gradcam(m, n, xs[n], cls)[..., None], (VIEW, VIEW)).numpy()[..., 0]
                    for n, m in models.items()]
            rows.append(dict(file=row.filename, true=row.label, pred=C.CLASS_NAMES[cls],
                             ensemble_border_share=border_share(np.mean(cams, 0)),
                             **{f"{n}_border_share": border_share(c) for n, c in zip(models, cams)}))
            if i % 100 == 0:
                print(f"  all-test grad-cam {i}/{len(test)}", flush=True)
        at = pd.DataFrame(rows)
        at.to_csv(os.path.join(C.RESULT_DIR, f"gradcam_border_share_all_test_seed{args.seed}.csv"), index=False)
        cols_bs = [c for c in at.columns if c.endswith("_border_share")]
        print("\nAll test images, mean border share:")
        print(at[cols_bs].agg(["mean", "std"]).round(3).to_string())
        print(at.groupby("true")["ensemble_border_share"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
