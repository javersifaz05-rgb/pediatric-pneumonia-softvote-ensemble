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

Full tables (per seed, patient-level bootstrap CIs, per-class metrics, exact McNemar tests, subset and extended ablations) are in [`results/results.md`](results/results.md). Its last section repeats the AUC and ECE values with three decimals, as printed in the paper.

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

No GPU or dataset is needed for this step.

```bash
pip install numpy pandas scikit-learn scipy matplotlib
CXR_OUT_DIR=. python code/evaluate.py      # rewrites results/ from predictions/
```

## Full pipeline

1. Download the dataset (Kermany et al., Mendeley Data, doi:10.17632/rscbjbr9sj.2) and keep its original layout: `chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}`.
2. Set the paths and run the steps in order:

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
