"""Two setup steps before full training.

1. Make a downsized copy of the dataset (longest side 512 px, aspect ratio
   kept). The original JPEGs are 1-2k px; decoding and resizing them on the
   CPU was the bottleneck (about 1 s per batch). Every model resizes to
   224-300 px anyway, so the results are unchanged apart from interpolation.
2. Check that every backbone, including the optional extra ones, builds,
   predicts and gives a Grad-CAM map.

Usage:  python prep_fast.py /content/cxr_data /content/cxr_small
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

MAX_SIDE = 512


def shrink(job):
    src, dst = job
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im = Image.open(src)
    im.load()
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    im.save(dst, quality=95)


def main():
    src_root, dst_root = sys.argv[1], sys.argv[2]
    jobs = []
    for split in ("train", "val", "test"):
        for root, _, files in os.walk(os.path.join(src_root, split)):
            for f in files:
                if f.lower().endswith((".jpeg", ".jpg", ".png")):
                    s = os.path.join(root, f)
                    jobs.append((s, os.path.join(dst_root, os.path.relpath(s, src_root))))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(shrink, jobs))
    print(f"{len(jobs)} images -> {dst_root}")

    import config as C
    from models import build_model, gradcam, unfreeze_top
    for name in C.ALL_MODELS:
        model, backbone = build_model(name)
        x = np.random.rand(1, C.IMG_SIZE[name], C.IMG_SIZE[name], 3).astype("float32")
        p = model.predict(x, verbose=0)
        cam = gradcam(model, name, x, 0)
        unfreeze_top(backbone, C.UNFREEZE_LAYERS[name])
        print(f"[ok] {name}: {model.count_params() / 1e6:.1f}M params, "
              f"pred {p.shape}, cam {cam.shape}")


if __name__ == "__main__":
    main()
