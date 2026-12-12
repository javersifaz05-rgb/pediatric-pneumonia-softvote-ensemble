# Soft-Voting CNN Ensemble for Three-Class Pediatric Pneumonia (Patient-Level Evaluation)

Code, split lists, saved predictions and results for the paper

> **A Soft-Voting CNN Ensemble for Three-Class Pediatric Pneumonia Classification from Chest X-Rays with Patient-Level Evaluation**
> MD Jahidul Islam and Jubayer Ahamed, American International University-Bangladesh (AIUB).

The ensemble averages the softmax outputs of four ImageNet-pretrained CNNs (VGG16, ResNet50, DenseNet121, Xception) to classify pediatric chest X-rays from the Kermany dataset as **normal, bacterial or viral pneumonia**. The evaluation is built so that the test set cannot inflate the result:

- the training pool is split **by patient** (class-aware patient key) and exact duplicates are removed with MD5;
- every checkpoint, ensemble weight and optional configuration is chosen on **validation data only**;
- each backbone is trained with **three seeds** (0, 1, 2) and results are reported as mean ± SD;
- the official 624-image test set is predicted once.

## Main results (official test set, 624 images)

| Model | Accuracy (%) | Border-masked acc. (%) | Macro AUC | ECE |
|---|---|---|---|---|
| VGG16 | 82.91 ± 1.22 | 39.58 ± 13.05 | 0.944 | 0.042 |
| ResNet50 | 82.26 ± 0.52 | 67.63 ± 1.12 | 0.944 | 0.043 |
| DenseNet121 | 84.08 ± 0.24 | 54.49 ± 2.39 | 0.954 | 0.061 |
| Xception | 82.32 ± 1.91 | 55.98 ± 4.84 | 0.948 | 0.039 |
| **Soft vote (4)** | **85.20 ± 1.44** | 60.79 ± 14.20 | 0.959 | 0.064 |

Full tables (per seed, key-cluster bootstrap CIs, per-class metrics, exact McNemar tests, subset and extended ablations) are in [`results/results.md`](results/results.md). Its last section repeats the AUC and ECE values with three decimals, as printed in the paper.

## Repository layout

```
code/          pipeline (config, split, training, evaluation, Grad-CAM)
split/         full split manifest (train / val / test, patient keys, MD5) and the val / test image lists
predictions/   saved softmax outputs of every model and seed (.npz)
results/       result tables (.md / .csv) produced by evaluate.py
figures/       confusion matrix, ROC curves and Grad-CAM figure
```

Each `predictions/<model>_seed<k>.npz` holds `val_files`, `val_y`, `val_p`, `test_files`, `test_y`, `test_p`, `masked_p` (test with the outer 10% blacked out) and the flip-TTA outputs `val_p_flip`, `test_p_flip`. Labels: 0 = NORMAL, 1 = BACTERIA, 2 = VIRUS.

## Reproducing the tables from the saved predictions

No GPU and no dataset are needed for this step; it takes under a minute on a laptop.

**Step 1. Get the code and install the packages**

```bash
git clone https://github.com/javersifaz05-rgb/pediatric-pneumonia-softvote-ensemble.git
cd pediatric-pneumonia-softvote-ensemble
pip install numpy pandas scikit-learn scipy matplotlib
```

**Step 2. Recompute every table from `predictions/`**

Linux / macOS:

```bash
CXR_OUT_DIR=. python code/evaluate.py
```

Windows (PowerShell):

```powershell
$env:CXR_OUT_DIR = "."
python code/evaluate.py
```

This rewrites `results/` from the saved softmax outputs. Nothing is retrained and no choice is made on the test set.

**Step 3. Check the output against the paper**

`git diff results/` should show no changes. The main numbers to look for in `results/results.md`:

| Paper item | Value | Where in `results/results.md` |
|---|---|---|
| Ensemble test accuracy | 85.20 ± 1.44 % | "Test accuracy (%), mean ± SD over seeds" |
| Best single member (DenseNet121) | 84.08 ± 0.24 % | same table |
| Hard vote / val-weighted soft vote / deep ensemble | 85.26 / 85.20 / 85.74 % | same table |
| Key-cluster bootstrap 95 % CIs, seeds 0 / 1 / 2 | 80.64–87.96, 83.25–90.07, 80.41–87.86 % | "Soft-vote ensemble per seed" |
| Macro AUC / ECE of the ensemble | 0.959 / 0.064 | "Values with three decimals" |
| Accuracy with borders masked | 60.79 ± 14.20 % | "Test accuracy" table, last column |
| McNemar tests, ensemble vs each member | per seed | "Exact McNemar test" |
| Best subset (validation-selected) | VGG16 + DenseNet121 + Xception | "Ablation over model subsets" |
| Extended search (126 configurations) | four members + flip TTA | "Extended analysis" |
| Discussion: selection on the test set (not our result) | 86.06 % / 89.21 % / 90.06 %; 39.6 % key overlap | `results/test_selection_audit.md`, from `python code/test_selection_audit.py` |

The Grad-CAM border shares (paper: ensemble 0.29) are in `results/gradcam_border_share_all_test_seed1.csv`; recomputing them needs the trained models (see below).

**How the confidence intervals are computed.** Several test images can come from the same child, so the bootstrap resamples *keys*, not images: the 624 test images are grouped by the class-aware patient key taken from the file name (428 keys, 82 with more than one image), and 2,000 key-cluster resamples (seed 42) give the percentile interval. See `bootstrap_ci` in `code/evaluate.py`. These keys are derived from file names and are not verified patient identities, so this is a key-cluster bootstrap rather than a verified patient-level one, and the intervals may still be slightly too narrow.

## Full pipeline

1. Download the dataset (Kermany et al., Mendeley Data, doi:10.17632/rscbjbr9sj.2) and keep its original layout: `chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}`.
2. Install the training packages (`pip install -r requirements.txt`), set the paths and run the steps in order:

```bash
python code/prep_fast.py /path/to/chest_xray /path/to/chest_xray_512   # copy with longer side <= 512 px
export CXR_RAW_DIR=/path/to/chest_xray_512
export CXR_OUT_DIR=/path/to/outputs
python code/make_split.py          # de-duplication, class-aware patient key, patient-grouped split (seed 42)
python code/train.py               # 4 backbones x seeds 0, 1, 2
python code/train.py --models efficientnetv2s convnexttiny   # optional extended analysis
python code/evaluate.py            # all tables and figures
python code/gradcam_ensemble.py --seed 1   # Grad-CAM maps and border share (seed-1 models, as in the paper)
```

`make_split.py` writes the full split manifest (train / val / test, with patient keys) to `$CXR_OUT_DIR/split_manifest.csv`. The manifest used in the paper is committed as [`split/split_manifest.csv`](split/split_manifest.csv) (5,830 images; train 4,683 / val 523 / test 624; 3,304 / 365 / 428 patients, no patient in two splits). The split is deterministic, so rerunning `make_split.py` gives the same lists. `code/run_pipeline_kaggle.ipynb` runs the same steps on Kaggle (2 x T4 GPUs).

Environment used: TensorFlow 2.21 / Keras 3.13, Python 3.12, NVIDIA Tesla T4 (Kaggle and Google Colab).

## Notes

- The bacterial and viral classes are read from the file names (`personN_bacteria_*`, `personN_virus_*`). The dataset numbers bacterial and viral patients separately, so the patient key includes the class.
- The models are research prototypes and have not been evaluated in clinical use.

## License

Code is released under the MIT License (see `LICENSE`). The chest X-ray images are not included and remain under the license of the original dataset.
