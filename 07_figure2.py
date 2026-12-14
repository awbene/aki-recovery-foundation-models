"""
Step 7: Figure 2 of the manuscript (temporal test set, 48-h landmark) in a 2 x 2 layout for page width:
(A) ROC curves, (B) calibration by deciles, (C) decision curves, (D) shared legend.
Uses the saved test-set predictions of 03_models.py (no refitting).
Env: SUFFIX_RUN (e.g. "_cr", "_L24") to draw another analysis; DCA=nonrecovery draws the decision curves for identifying
non-recovery (risk = 1 - predicted probability of recovery; action = nephrology follow-up), with the plausible threshold
range 10-50% shaded. Output: figures/figure2_test_performance{suffix}.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
SUF = os.environ.get("SUFFIX_RUN", "")
z = np.load(HERE / "results" / f"test_predictions{SUF}.npz")
perf = pd.read_csv(HERE / "results" / f"performance{SUF}.csv").set_index("model")
y = z["y"]
NAMES = {"M1": "LR reference", "M2": "LR + urine", "M3": "LR + t0-alpha", "M4": "LR + urine + t0-alpha",
         "M5": "XGBoost", "M6": "TabPFN", "M7": "TabPFN + t0-alpha", "M8": "t0-alpha zero-shot", "M9": "Mitra",
         "M10": "Mitra + t0-alpha"}
OI = dict(zip(NAMES, ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
                      "#7F7F7F", "#882255"]))
LW = {"M1": 2.6, "M3": 2.2, "M6": 2.2, "M8": 2.6, "M9": 2.2}
models = [m for m in NAMES if m in z.files]
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16, "xtick.labelsize": 14,
                     "ytick.labelsize": 14})


def net_benefit(p, thr):
    n = len(y)
    return np.array([((p >= t) & (y == 1)).sum() / n - ((p >= t) & (y == 0)).sum() / n * t / (1 - t) for t in thr])


fig, ax = plt.subplots(2, 2, figsize=(14, 13))
a, b, c, d = ax.flat
for m in models:
    fpr, tpr, _ = roc_curve(y, z[m])
    a.plot(fpr, tpr, color=OI[m], lw=LW.get(m, 1.6))
a.plot([0, 1], [0, 1], ls=":", c="grey")
a.set(xlabel="1 − specificity", ylabel="Sensitivity", title="A  ROC curves", xlim=(0, 1), ylim=(0, 1.01))
a.set_aspect("equal")

for m in [m for m in models if m != "M8"]:
    q = pd.qcut(z[m], 10, duplicates="drop")
    g = pd.DataFrame({"p": z[m], "y": y, "q": q}).groupby("q", observed=True).mean()
    b.plot(g.p, g.y, "o-", color=OI[m], ms=5, lw=LW.get(m, 1.6) * 0.8)
top = 1.0 if y.mean() > 0.35 else 0.8
b.plot([0, top], [0, top], ls=":", c="grey")
b.set(xlabel="Predicted probability of recovery", ylabel="Observed proportion recovered",
      title="B  Calibration (deciles of predicted risk)", xlim=(0, top), ylim=(0, top))
b.set_aspect("equal")

NONREC = os.environ.get("DCA", "recovery") == "nonrecovery"
if NONREC:                                             # decision: refer patients at risk of NON-recovery
    y_dca = 1 - y
    thr = np.linspace(0.05, 0.8, 76)
    c.axvspan(0.1, 0.5, color="#EEEEEE", zorder=0)
else:
    y_dca = y
    thr = np.linspace(0.05, 0.6, 56)
prev = y_dca.mean()


def nb(p, t_):
    n = len(y_dca)
    return np.array([((p >= t) & (y_dca == 1)).sum() / n - ((p >= t) & (y_dca == 0)).sum() / n * t / (1 - t) for t in t_])


for m in [m for m in models if m != "M8"]:
    c.plot(thr, nb(1 - z[m] if NONREC else z[m], thr), color=OI[m], lw=LW.get(m, 1.6))
c.plot(thr, prev - (1 - prev) * thr / (1 - thr), c="grey", ls="--", lw=1.8)
c.axhline(0, c="grey", ls=":", lw=1.8)
c.set(xlabel="Threshold probability of non-recovery" if NONREC else "Threshold probability", ylabel="Net benefit",
      title="C  Decision curves" + (" (identifying non-recovery)" if NONREC else ""),
      ylim=(-0.05, prev + 0.03), xlim=(thr[0], thr[-1]))

d.axis("off")
handles = [Line2D([0], [0], color=OI[m], lw=3, label=f"{NAMES[m]}  (AUROC {perf.loc[m].test_auroc:.2f})")
           for m in models]
handles += [Line2D([0], [0], color="grey", ls="--", lw=2,
                   label="Refer all (C)" if NONREC else "Treat all as recovering (C)"),
            Line2D([0], [0], color="grey", ls=":", lw=2, label="Reference line / treat none")]
d.legend(handles=handles, loc="center", frameon=False, fontsize=15, title=f"Test set: n = {len(y):,}, "
         f"recovered {int(y.sum()):,}", title_fontsize=15, handlelength=2.5, labelspacing=0.7)
sns.despine(fig)
plt.tight_layout()
plt.savefig(HERE / "figures" / f"figure2_test_performance{SUF}.png", dpi=300, bbox_inches="tight")
print("saved")
