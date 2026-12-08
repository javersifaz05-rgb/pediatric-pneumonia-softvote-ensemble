"""Compute every number the paper needs from the saved predictions.

Reads predictions/<model>_seed<k>.npz (written by train.py) and writes
results/results.md plus CSV files and figures. Nothing here trains or
selects a model on the test set; the only selection (best model subset)
is made on the validation set and reported as such.

Outputs:
  * per-model and ensemble test accuracy, mean +- std over seeds
  * per-class precision / recall / F1, macro AUC, ECE (calibration)
  * exact McNemar test of the ensemble vs each member, for every seed
  * key-cluster bootstrap (filename-derived patient keys) 95% CI of ensemble accuracy, per seed
  * baselines: hard voting, val-accuracy-weighted soft voting,
    multi-seed deep ensemble
  * ablation over all 15 model subsets (val and test accuracy)
  * border-masking check (accuracy with image edges blacked out)
  * confusion matrix and ROC figures for the first seed

Usage:  python evaluate.py
"""
import itertools
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

import config as C

PRETTY = {"vgg16": "VGG16", "resnet50": "ResNet50",
          "densenet121": "DenseNet121", "xception": "Xception",
          "efficientnetv2s": "EfficientNetV2-S", "convnexttiny": "ConvNeXt-T"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load():
    runs = {}
    for name in C.ALL_MODELS:
        for seed in C.SEEDS:
            f = os.path.join(C.PRED_DIR, f"{name}_seed{seed}.npz")
            if os.path.exists(f):
                runs[(name, seed)] = dict(np.load(f, allow_pickle=False))
    if not runs:
        raise SystemExit(f"No prediction files in {C.PRED_DIR}. Run train.py first.")
    # all runs must list the same images in the same order
    ref = next(iter(runs.values()))
    for key, r in runs.items():
        for part in ("val", "test"):
            if not np.array_equal(r[f"{part}_files"], ref[f"{part}_files"]):
                raise SystemExit(f"Image order differs for {key} ({part}).")
    seeds = sorted({s for (_, s) in runs if all((m, s) in runs for m in C.MODELS)})
    core = {k for k in runs if k[0] in C.MODELS}
    missing = sorted(core ^ {(m, s) for m in C.MODELS for s in seeds})
    if missing:
        print("[warn] incomplete runs ignored for the ensemble:", missing)
    return runs, seeds, ref["val_y"], ref["test_y"]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def acc(y, p):
    return float(np.mean(p.argmax(1) == y))


def ece(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def mcnemar_exact(y, p_a, p_b):
    """b = only A correct, c = only B correct; two-sided exact binomial p."""
    ca, cb = p_a.argmax(1) == y, p_b.argmax(1) == y
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = 1.0 if b + c == 0 else min(1.0, 2 * binom.cdf(min(b, c), b + c, 0.5))
    return b, c, p


def patient_key(path):
    """Class-aware patient key from a file path (same rule as make_split.py)."""
    path = str(path).replace("\\", "/")
    fname, cls = path.split("/")[-1], path.split("/")[-2]
    m = re.match(r"^(person\d+)_(bacteria|virus)", fname, re.I)
    if m:
        return f"{m.group(1).lower()}_{m.group(2).lower()}"
    m = re.match(r"^((?:NORMAL2-)?IM-\d+)-", fname, re.I)
    return f"{cls}_{m.group(1)}" if m else fname


TEST_GROUPS = None  # set in main(): patient index of every test image


def bootstrap_ci(y, p, groups=None):
    """95% percentile CI of accuracy. With `groups`, patients (not images) are
    resampled, so all images of one child stay together (cluster bootstrap)."""
    correct = (p.argmax(1) == y).astype(float)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    groups = TEST_GROUPS if groups is None else groups
    if groups is None:
        idx = rng.integers(0, len(y), size=(C.BOOTSTRAP_RESAMPLES, len(y)))
        a = correct[idx].mean(1)
    else:
        G = int(groups.max()) + 1
        sums = np.bincount(groups, correct, G)
        cnts = np.bincount(groups, None, G)
        idx = rng.integers(0, G, size=(C.BOOTSTRAP_RESAMPLES, G))
        a = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def full_metrics(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p.argmax(1),
                                                      labels=range(C.NUM_CLASSES),
                                                      zero_division=0)
    auc = roc_auc_score(y, p, multi_class="ovr", average=None)
    return dict(acc=acc(y, p), precision=pr, recall=rc, f1=f1, support=sup,
                auc=auc, macro_auc=float(np.mean(auc)), macro_f1=float(np.mean(f1)),
                ece=ece(y, p))


def soft_vote(prob_list, weights=None):
    w = np.ones(len(prob_list)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    return sum(wi * p for wi, p in zip(w, prob_list))


def hard_vote(prob_list):
    """Majority of argmax votes; ties go to the class with the highest mean probability."""
    votes = np.stack([p.argmax(1) for p in prob_list], 1)
    mean_p = soft_vote(prob_list)
    out = np.zeros_like(mean_p)
    for i in range(len(votes)):
        counts = np.bincount(votes[i], minlength=C.NUM_CLASSES)
        tied = np.flatnonzero(counts == counts.max())
        out[i, tied[np.argmax(mean_p[i, tied])]] = 1.0
    return out


def ms(values, pct=True):
    v = np.asarray(values) * (100 if pct else 1)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_cm(y, p, path, title):
    cm = confusion_matrix(y, p.argmax(1), labels=range(C.NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(C.NUM_CLASSES):
        for j in range(C.NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(C.NUM_CLASSES), C.CLASS_NAMES)
    ax.set_yticks(range(C.NUM_CLASSES), C.CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return cm


def plot_roc(y, p, path, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for k, cls in enumerate(C.CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y == k, p[:, k])
        ax.plot(fpr, tpr, label=f"{cls} (AUC {roc_auc_score(y == k, p[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Extended analysis: extra backbones and test-time augmentation
# ---------------------------------------------------------------------------
def _p(run, part, tta):
    """Probabilities of one run; with TTA, the mean of the plain and flipped image."""
    p = run[f"{part}_p"]
    return (p + run[f"{part}_p_flip"]) / 2 if tta else p


def extended(runs, seeds, yv, yt, ens_test):
    """Every subset of the available backbones, with and without flip TTA.
    The configuration is chosen on VALIDATION accuracy (ties: fewer models,
    then no TTA); its test accuracy is reported once, next to the paper's
    four-model soft vote."""
    extras = [m for m in C.EXTRA_MODELS if all((m, s) in runs for s in seeds)]
    pool = C.MODELS + extras
    has_flip = all("val_p_flip" in runs[(m, s)] for m in pool for s in seeds)
    if not extras and not has_flip:
        return []
    out = ["\n## Extended analysis: extra backbones and flip TTA (selected on validation)\n"]

    if extras:
        out.append("| Extra backbone | Val acc (%) | Test acc (%) | Test acc, borders masked (%) |"
                   "\n|---|---|---|---|")
        for m in extras:
            out.append(f"| {PRETTY[m]} | {ms([acc(yv, runs[(m, s)]['val_p']) for s in seeds])} | "
                       f"{ms([acc(yt, runs[(m, s)]['test_p']) for s in seeds])} | "
                       f"{ms([acc(yt, runs[(m, s)]['masked_p']) for s in seeds])} |")

    rows = []
    for tta in ([False, True] if has_flip else [False]):
        for k in range(1, len(pool) + 1):
            for sub in itertools.combinations(pool, k):
                va = [acc(yv, soft_vote([_p(runs[(m, s)], "val", tta) for m in sub])) for s in seeds]
                ta = [acc(yt, soft_vote([_p(runs[(m, s)], "test", tta) for m in sub])) for s in seeds]
                rows.append(dict(subset=" + ".join(PRETTY[m] for m in sub), members=sub, n=k,
                                 tta=tta, val_mean=np.mean(va), test_mean=np.mean(ta),
                                 val=ms(va), test=ms(ta)))
    tab = pd.DataFrame(rows).sort_values(["val_mean", "n", "tta"], ascending=[False, True, True])
    tab.drop(columns="members").to_csv(os.path.join(C.RESULT_DIR, "extended_ablation.csv"),
                                       index=False)
    out.append(f"\nTop 15 of {len(tab)} configurations by validation accuracy "
               "(full list in extended_ablation.csv):\n")
    out.append("| Subset | TTA | Val acc (%) | Test acc (%) |\n|---|---|---|---|")
    for _, r in tab.head(15).iterrows():
        out.append(f"| {r.subset} | {'yes' if r.tta else 'no'} | {r.val} | {r.test} |")

    best = tab.iloc[0]
    sel = {s: soft_vote([_p(runs[(m, s)], "test", best.tta) for m in best.members]) for s in seeds}
    out.append(f"\n**Validation-selected configuration:** {best.subset}, TTA "
               f"{'on' if best.tta else 'off'}. Test accuracy {best.test} %.\n")
    out.append("| Seed | Selected config acc (%) | 95% key-cluster bootstrap CI | Paper ensemble (4) acc (%) | "
               "Selected only | Paper only | McNemar p |\n|---|---|---|---|---|---|---|")
    for s in seeds:
        lo, hi = bootstrap_ci(yt, sel[s])
        b, c, pval = mcnemar_exact(yt, sel[s], ens_test[s])
        out.append(f"| {s} | {acc(yt, sel[s]) * 100:.2f} | {lo * 100:.2f}–{hi * 100:.2f} | "
                   f"{acc(yt, ens_test[s]) * 100:.2f} | {b} | {c} | {pval:.2g} |")
    fm = [full_metrics(yt, sel[s]) for s in seeds]
    out.append(f"\nSelected config: macro F1 {ms([f['macro_f1'] for f in fm], False)}, "
               f"macro AUC {ms([f['macro_auc'] for f in fm], False)}, "
               f"ECE {ms([f['ece'] for f in fm], False)}; per-class recall "
               + ", ".join(f"{cls} {ms([f['recall'][k] for f in fm], False)}"
                           for k, cls in enumerate(C.CLASS_NAMES)))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(C.RESULT_DIR, exist_ok=True)
    runs, seeds, yv, yt = load()
    global TEST_GROUPS
    test_files = next(iter(runs.values()))["test_files"]
    _, TEST_GROUPS = np.unique([patient_key(f) for f in test_files], return_inverse=True)
    M = C.MODELS
    md = ["# Results (generated by evaluate.py)\n",
          f"Seeds: {seeds}. Test images: {len(yt)}. Validation images: {len(yv)}.\n"]

    # ---- per seed: members, ensemble, baselines, tests ----------------------
    rows, mc_rows = [], []
    ens_test, ens_val, ens_masked = {}, {}, {}
    for s in seeds:
        tp = [runs[(m, s)]["test_p"] for m in M]
        vp = [runs[(m, s)]["val_p"] for m in M]
        mp = [runs[(m, s)]["masked_p"] for m in M]
        ens_test[s], ens_val[s], ens_masked[s] = soft_vote(tp), soft_vote(vp), soft_vote(mp)
        val_acc = [acc(yv, p) for p in vp]
        row = {"seed": s}
        for m, p, pm in zip(M, tp, mp):
            row[m] = acc(yt, p)
            row[f"{m}_masked"] = acc(yt, pm)
        row["soft_vote"] = acc(yt, ens_test[s])
        row["soft_vote_masked"] = acc(yt, ens_masked[s])
        row["hard_vote"] = acc(yt, hard_vote(tp))
        row["weighted_soft_vote"] = acc(yt, soft_vote(tp, weights=val_acc))
        lo, hi = bootstrap_ci(yt, ens_test[s])
        row["soft_vote_ci_low"], row["soft_vote_ci_high"] = lo, hi
        rows.append(row)
        for m, p in zip(M, tp):
            b, c, pval = mcnemar_exact(yt, ens_test[s], p)
            mc_rows.append(dict(seed=s, comparator=PRETTY[m], ensemble_only=b,
                                comparator_only=c, p_value=pval))
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(C.RESULT_DIR, "per_seed_accuracy.csv"), index=False)
    mc = pd.DataFrame(mc_rows)
    mc.to_csv(os.path.join(C.RESULT_DIR, "mcnemar.csv"), index=False)

    # multi-seed deep ensemble (all models x all seeds)
    deep = soft_vote([runs[(m, s)]["test_p"] for m in M for s in seeds])

    # ---- Table: accuracy mean +- std ----------------------------------------
    md.append("\n## Test accuracy (%), mean ± SD over seeds\n")
    md.append("| Model | Accuracy | Accuracy, borders masked |\n|---|---|---|")
    for m in M:
        md.append(f"| {PRETTY[m]} | {ms(per_seed[m])} | {ms(per_seed[m + '_masked'])} |")
    md.append(f"| **Soft-vote ensemble (4)** | **{ms(per_seed['soft_vote'])}** | "
              f"{ms(per_seed['soft_vote_masked'])} |")
    md.append(f"| Hard-vote ensemble (4) | {ms(per_seed['hard_vote'])} | |")
    md.append(f"| Val-accuracy-weighted soft vote | {ms(per_seed['weighted_soft_vote'])} | |")
    md.append(f"| Deep ensemble (4 models × {len(seeds)} seeds) | {acc(yt, deep) * 100:.2f} | |")

    md.append("\n## Soft-vote ensemble per seed\n")
    md.append("| Seed | Correct | Accuracy (%) | 95% key-cluster bootstrap CI |\n|---|---|---|---|")
    for _, r in per_seed.iterrows():
        md.append(f"| {int(r.seed)} | {round(r.soft_vote * len(yt))} | {r.soft_vote * 100:.2f} | "
                  f"{r.soft_vote_ci_low * 100:.2f}–{r.soft_vote_ci_high * 100:.2f} |")

    # ---- per-class metrics (mean over seeds) --------------------------------
    fm = [full_metrics(yt, ens_test[s]) for s in seeds]
    md.append("\n## Ensemble per-class metrics, mean ± SD over seeds\n")
    md.append("| Class | Precision | Recall | F1 | AUC | Support |\n|---|---|---|---|---|---|")
    for k, cls in enumerate(C.CLASS_NAMES):
        md.append(f"| {cls} | {ms([f['precision'][k] for f in fm], False)} | "
                  f"{ms([f['recall'][k] for f in fm], False)} | {ms([f['f1'][k] for f in fm], False)} | "
                  f"{ms([f['auc'][k] for f in fm], False)} | {fm[0]['support'][k]} |")
    md.append(f"\nMacro F1: {ms([f['macro_f1'] for f in fm], False)}; "
              f"macro AUC: {ms([f['macro_auc'] for f in fm], False)}; "
              f"ECE: {ms([f['ece'] for f in fm], False)}")
    member_ece = {m: [ece(yt, runs[(m, s)]['test_p']) for s in seeds] for m in M}
    md.append("Member ECE: " + ", ".join(f"{PRETTY[m]} {ms(v, False)}" for m, v in member_ece.items()))

    # ---- the same values with three decimals, as printed in the paper ------
    def m3(v):
        return f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"
    md.append("\n## Values with three decimals (as in the paper's tables), mean ± SD over seeds\n")
    md.append("| Model | Macro AUC | ECE |\n|---|---|---|")
    for m in M:
        fmm = [full_metrics(yt, runs[(m, s)]["test_p"]) for s in seeds]
        md.append(f"| {PRETTY[m]} | {m3([f['macro_auc'] for f in fmm])} | {m3([f['ece'] for f in fmm])} |")
    md.append(f"| Soft-vote ensemble (4) | {m3([f['macro_auc'] for f in fm])} | {m3([f['ece'] for f in fm])} |")
    tta = [full_metrics(yt, soft_vote([_p(runs[(m, s)], 'test', True) for m in M])) for s in seeds]
    md.append(f"| Soft-vote ensemble (4) + flip TTA | {m3([f['macro_auc'] for f in tta])} | {m3([f['ece'] for f in tta])} |")
    md.append("\nEnsemble per-class AUC: " + ", ".join(
        f"{cls} {m3([f['auc'][k] for f in fm])}" for k, cls in enumerate(C.CLASS_NAMES)))

    # ---- McNemar ------------------------------------------------------------
    md.append("\n## Exact McNemar test, ensemble vs each member (every seed)\n")
    md.append("| Seed | Comparator | Ensemble only | Comparator only | p (two-sided) | "
              "p × 4 (Bonferroni) |\n|---|---|---|---|---|---|")
    for _, r in mc.iterrows():
        md.append(f"| {int(r.seed)} | {r.comparator} | {r.ensemble_only} | {r.comparator_only} | "
                  f"{r.p_value:.2g} | {min(1, r.p_value * 4):.2g} |")

    # ---- subset ablation ----------------------------------------------------
    abl = []
    for k in range(1, len(M) + 1):
        for sub in itertools.combinations(M, k):
            va = [acc(yv, soft_vote([runs[(m, s)]["val_p"] for m in sub])) for s in seeds]
            ta = [acc(yt, soft_vote([runs[(m, s)]["test_p"] for m in sub])) for s in seeds]
            abl.append(dict(subset=" + ".join(PRETTY[m] for m in sub), n=k,
                            val_mean=np.mean(va), test_mean=np.mean(ta),
                            val=ms(va), test=ms(ta)))
    abl = pd.DataFrame(abl).sort_values("val_mean", ascending=False)
    abl.to_csv(os.path.join(C.RESULT_DIR, "subset_ablation.csv"), index=False)
    best = abl.iloc[0]
    md.append("\n## Ablation over model subsets (soft vote), sorted by VALIDATION accuracy\n")
    md.append("| Subset | Val acc (%) | Test acc (%) |\n|---|---|---|")
    for _, r in abl.iterrows():
        md.append(f"| {r.subset} | {r.val} | {r.test} |")
    md.append(f"\nSubset chosen on validation: **{best.subset}** → test {best.test} %. "
              "Report this as the validation-selected configuration; do not pick a "
              "subset by its test accuracy.")

    # ---- figures for the first seed (declared in advance, not chosen) -------
    s0 = seeds[0]
    cm = plot_cm(yt, ens_test[s0], os.path.join(C.RESULT_DIR, "fig_confusion_matrix.png"),
                 f"Soft-vote ensemble, seed {s0}")
    plot_roc(yt, ens_test[s0], os.path.join(C.RESULT_DIR, "fig_roc.png"),
             f"Soft-vote ensemble, seed {s0}")
    md.append(f"\n## Confusion matrix, seed {s0} (rows true, columns predicted)\n")
    md.append("| | " + " | ".join(C.CLASS_NAMES) + " |\n|---|---|---|---|")
    for k, cls in enumerate(C.CLASS_NAMES):
        md.append(f"| {cls} | " + " | ".join(str(v) for v in cm[k]) + " |")

    md += extended(runs, seeds, yv, yt, ens_test)

    with open(os.path.join(C.RESULT_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWritten to {C.RESULT_DIR}")


if __name__ == "__main__":
    main()
