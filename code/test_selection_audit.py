"""How much would common evaluation shortcuts raise our own numbers?

Uses only the saved predictions and the split manifest; nothing is trained.
These numbers are reported in the Discussion of the paper. They are NOT our
result: every choice below is made by looking at the test set, which the
paper's protocol forbids.

  0. the three of six models with the best test accuracy, averaged with equal
     weights (mean over the three seeds)                -> about 86.1 %
  1. class weights of the paper's 4-model soft vote tuned on the test set
     (mean over the three seeds)                        -> about 89.2 %
  2. model subset, flip TTA, class weights AND seed all picked on the test
     set (best single run)                              -> about 90.1 %
  3. image-level 80/20 random split of all images: share of test images whose
     filename-derived key also appears in training      -> about 40 %

Usage:  python test_selection_audit.py      (from the repository root or code/)
"""
import itertools
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "predictions")
MODELS = ["vgg16", "resnet50", "densenet121", "xception", "efficientnetv2s", "convnexttiny"]
PAPER = MODELS[:4]
SEEDS = [0, 1, 2]
GRID = np.exp(np.linspace(np.log(0.05), np.log(5), 41))   # weights for bacterial, viral


def tuned_on_test(p, y):
    best = 0.0
    for a in GRID:
        for c in GRID:
            best = max(best, ((p * np.array([1.0, a, c])).argmax(1) == y).mean())
    return best


def main():
    top3, weights_tuned, everything = [], [], []
    for s in SEEDS:
        z = {m: np.load(os.path.join(PRED, f"{m}_seed{s}.npz"), allow_pickle=True) for m in MODELS}
        y = z[PAPER[0]]["test_y"]
        ranked = sorted(MODELS, key=lambda m: -(z[m]["test_p"].argmax(1) == y).mean())
        top3.append((np.mean([z[m]["test_p"] for m in ranked[:3]], 0).argmax(1) == y).mean())
        weights_tuned.append(tuned_on_test(np.mean([z[m]["test_p"] for m in PAPER], 0), y))
        for r in range(1, len(MODELS) + 1):
            for sub in itertools.combinations(MODELS, r):
                for tta in (False, True):
                    p = np.mean([(z[m]["test_p"] + z[m]["test_p_flip"]) / 2 if tta else z[m]["test_p"]
                                 for m in sub], 0)
                    everything.append((tuned_on_test(p, y), s, " + ".join(sub), tta))
    best = max(everything)

    man = pd.read_csv(os.path.join(ROOT, "split", "split_manifest.csv"))
    shares = []
    for s in range(20):
        idx = np.random.RandomState(s).permutation(len(man))
        n = int(0.2 * len(man))
        te, tr = man.iloc[idx[:n]], man.iloc[idx[n:]]
        shares.append(te.patient.isin(set(tr.patient)).mean())

    lines = [
        "# Test-set selection audit (not our result; see the paper's Discussion)\n",
        f"- Best three of six models picked on test, per seed: "
        f"{', '.join(f'{100 * v:.2f}' for v in top3)} %; mean {100 * np.mean(top3):.2f} %",
        f"- Paper ensemble, class weights tuned on test, per seed: "
        f"{', '.join(f'{100 * v:.2f}' for v in weights_tuned)} %; mean {100 * np.mean(weights_tuned):.2f} %",
        f"- Everything picked on test (subset, TTA, class weights, seed): {100 * best[0]:.2f} % "
        f"(seed {best[1]}, {best[2]}, TTA {best[3]})",
        f"- Image-level 80/20 split, test images whose key is also in training: "
        f"{100 * np.mean(shares):.1f} % (sd {100 * np.std(shares):.1f}, 20 random splits)",
    ]
    out = os.path.join(ROOT, "results", "test_selection_audit.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
