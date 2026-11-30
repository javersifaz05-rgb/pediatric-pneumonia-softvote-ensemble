"""Build a reproducible, patient-level train/validation split.

Fixes from the original pipeline:
  * the split is seeded (SPLIT_SEED), so it can be recreated exactly;
  * the split is grouped by patient, so no patient is in both train and val;
  * exact duplicate files (same bytes) are removed from the train/val pool;
  * the test folder is checked for patient and duplicate overlap.

No files are moved. The result is a CSV manifest that train.py reads.

Usage (Colab):  python make_split.py
"""
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as C

IMG_EXT = (".jpeg", ".jpg", ".png")


def label_from(folder, fname):
    if folder == "NORMAL":
        return "NORMAL"
    low = fname.lower()
    if "bacteria" in low:
        return "BACTERIA"
    if "virus" in low:
        return "VIRUS"
    return None


def patient_from(fname):
    """Kermany names: person123_bacteria_45.jpeg, IM-0115-0001.jpeg,
    NORMAL2-IM-1427-0001.jpeg."""
    m = re.match(r"^(person\d+)_", fname, re.I)
    if m:
        return m.group(1).lower()
    m = re.match(r"^((?:NORMAL2-)?IM-\d+)-", fname, re.I)
    if m:
        return m.group(1).upper()
    return os.path.splitext(fname)[0]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(split):
    rows = []
    # Works with the original Kermany layout (NORMAL/PNEUMONIA) and with the
    # old project layout data/raw/{train,val,test}/{NORMAL,BACTERIA,VIRUS}.
    for folder in ("NORMAL", "PNEUMONIA", "BACTERIA", "VIRUS"):
        d = os.path.join(C.RAW_DIR, split, folder)
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith(IMG_EXT):
                continue
            lab = label_from(folder, fname)
            if lab is None:
                print(f"[skip] cannot read label from {fname}")
                continue
            p = os.path.join(d, fname)
            rows.append(dict(relpath=os.path.relpath(p, C.RAW_DIR).replace("\\", "/"),
                             filename=fname, label=lab,
                             # person numbers are assigned separately for bacterial
                             # and viral cases, so the class is part of the patient key
                             patient=patient_from(fname) if lab == "NORMAL"
                             else lab + ":" + patient_from(fname),
                             source=split, md5=md5(p)))
    return pd.DataFrame(rows)


def main():
    if not os.path.isdir(C.RAW_DIR):
        sys.exit(f"RAW_DIR not found: {C.RAW_DIR}")
    os.makedirs(C.OUT_DIR, exist_ok=True)

    pool = pd.concat([scan("train"), scan("val")], ignore_index=True)
    test = scan("test")
    print(f"Pooled train+val: {len(pool)} images, test: {len(test)} images")
    if len(pool) == 0 or len(test) == 0:
        sys.exit(f"No images found under {C.RAW_DIR}/train|val|test. Check CXR_RAW_DIR.")

    # 1) exact duplicates inside the pool: keep the first copy
    dup = pool.duplicated("md5", keep="first")
    if dup.any():
        print(f"Removing {dup.sum()} exact duplicate images from the train/val pool")
        pool[dup][["filename", "md5"]].to_csv(
            os.path.join(C.OUT_DIR, "removed_duplicates.csv"), index=False)
    pool = pool[~dup].reset_index(drop=True)

    # 2) duplicates or patients shared with the test set
    test_dup = pool["md5"].isin(set(test["md5"]))
    test_pat = pool["patient"].isin(set(test["patient"]))
    print(f"Pool images identical to a test image: {test_dup.sum()}")
    print(f"Pool images whose patient is in test: {test_pat.sum()}")
    if test_dup.any() or test_pat.any():
        print("Dropping them so the test set stays patient- and image-disjoint.")
        pool = pool[~(test_dup | test_pat)].reset_index(drop=True)

    # 3) stratified, patient-grouped split (seeded)
    sgkf = StratifiedGroupKFold(n_splits=C.VAL_FOLDS, shuffle=True,
                                random_state=C.SPLIT_SEED)
    _, val_idx = next(sgkf.split(pool, pool["label"], groups=pool["patient"]))
    pool["split"] = "train"
    pool.loc[val_idx, "split"] = "val"
    test["split"] = "test"

    df = pd.concat([pool, test], ignore_index=True)
    df.to_csv(C.MANIFEST_CSV, index=False)

    # 4) sanity checks and a table for the paper
    tr = set(df[df.split == "train"].patient)
    va = set(df[df.split == "val"].patient)
    te = set(df[df.split == "test"].patient)
    assert not (tr & va), "patient overlap train/val"
    assert not (tr & te) and not (va & te), "patient overlap with test"

    table = (df.pivot_table(index="split", columns="label", values="filename",
                            aggfunc="count", fill_value=0)
               .reindex(index=["train", "val", "test"], columns=C.CLASS_NAMES))
    table["Total"] = table.sum(axis=1)
    pats = df.groupby("split").patient.nunique().reindex(["train", "val", "test"])
    table["Patients"] = pats
    print("\nTable I (new split):\n", table)
    table.to_csv(os.path.join(C.OUT_DIR, "table1_split_counts.csv"))
    print(f"\nManifest written to {C.MANIFEST_CSV}")


if __name__ == "__main__":
    main()
