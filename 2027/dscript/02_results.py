# %% [markdown]
# # D-SCRIPT results
#
# No GPU and no model here — this reads the score file `01_run_dscript.ipynb` wrote and
# turns it into numbers and figures.
#
# The table is split three ways on purpose. **C1** holds pairs where both proteins were in
# the seen 75%, **C2** one unseen, **C3** both unseen. For a trained model the gap between
# C1 and C3 is the interesting part: a large gap means a good deal of what looks like skill
# is recognition of familiar proteins. C3 is the honest headline.

# %% [markdown]
# ## Step 1 — Load

# %%
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from google.colab import drive
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

drive.mount("/content/drive")

BASE = "/content/drive/MyDrive/ppi_2027"
SCORE_PATH = f"{BASE}/scores/dscript_scores.csv"
MANIFEST_PATH = f"{BASE}/scores/dscript_scores.json"
RESULTS_DIR = f"{BASE}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

assert os.path.exists(SCORE_PATH), f"No scores at {SCORE_PATH}\nRun 01_run_dscript.ipynb first."

with open(MANIFEST_PATH) as f:
    manifest = json.load(f)
print("how these scores were produced:")
print(json.dumps(manifest, indent=2))

# %% [markdown]
# ## Step 2 — Join the scores to the labels
#
# The subset file is the authority on which pairs count and which split each belongs to.

# %%
import urllib.request

SUB_URL = ("https://raw.githubusercontent.com/AnkitShaw-100/Mentor-Project/"
           "main/2027/comparison/comparison_subset.tsv")
if not os.path.exists("/content/comparison_subset.tsv"):
    urllib.request.urlretrieve(SUB_URL, "/content/comparison_subset.tsv")

sub = pd.read_csv("/content/comparison_subset.tsv", sep="\t")
scores = pd.read_csv(SCORE_PATH).drop_duplicates(["Protein1", "Protein2"])
df = sub.merge(scores, on=["Protein1", "Protein2"], how="left")

assert df.score.notna().all(), (
    f"{int(df.score.isna().sum())} pairs have no score — run 01_run_dscript.ipynb again, "
    "it resumes from where it stopped")

y = df.Label.to_numpy()
s = df.score.to_numpy(dtype=float)
print(f"\n{len(df):,} pairs scored")
print(df.groupby("Split").agg(pairs=("Label", "size"),
                              interacting=("Label", "mean"),
                              mean_score=("score", "mean")).to_string())

# %% [markdown]
# ## Step 3 — Metrics per split
#
# **AUROC** and **AUPRC** need no threshold: they rank pairs and ask how well interacting
# ones float to the top. Everything after them does need one, so 0.5 is used — D-SCRIPT
# emits a probability, so 0.5 is its own natural cut rather than something tuned here.
#
# **Specificity** is TN/(TN+FP): of the pairs that genuinely do not interact, how many were
# correctly left alone.

# %%
SPLITS = ["C1", "C2", "C3", "ALL"]
THRESH = 0.5


def metrics(yy, ss, thresh=THRESH):
    pred = (ss >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
    return {
        "pairs": len(yy),
        "AUROC": roc_auc_score(yy, ss),
        "AUPRC": average_precision_score(yy, ss),
        "Accuracy": accuracy_score(yy, pred),
        "Precision": precision_score(yy, pred, zero_division=0),
        "Recall": recall_score(yy, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "F1": f1_score(yy, pred, zero_division=0),
        "MCC": matthews_corrcoef(yy, pred),
    }


rows = {}
for name in SPLITS:
    m = df.Split == name if name != "ALL" else np.ones(len(df), bool)
    rows[name] = metrics(y[m.to_numpy() if hasattr(m, "to_numpy") else m],
                         s[m.to_numpy() if hasattr(m, "to_numpy") else m])

table = pd.DataFrame(rows).T
print(table.round(4).to_string())

gap = table.loc["C1", "AUROC"] - table.loc["C3", "AUROC"]
print(f"\nC1 - C3 AUROC gap: {gap:+.4f}")
print("A large positive gap means the model leans on proteins it already knows.")

# %% [markdown]
# ## Step 4 — Confusion matrix on C3
#
# C3 is the only split where both proteins are new, so this is the matrix that describes
# how the model would behave on genuinely unseen proteins.

# %%
c3 = (df.Split == "C3").to_numpy()
pred3 = (s[c3] >= THRESH).astype(int)
cm = confusion_matrix(y[c3], pred3, labels=[0, 1])
print(f"Confusion matrix on C3 (cut at {THRESH}):\n")
print(pd.DataFrame(cm, index=["truly no", "truly yes"],
                   columns=["predicted no", "predicted yes"]).to_string())

# %% [markdown]
# ## Step 5 — Plots

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

for name in ["C1", "C2", "C3"]:
    m = (df.Split == name).to_numpy()
    fpr, tpr, _ = roc_curve(y[m], s[m])
    ax[0].plot(fpr, tpr, lw=1.6,
               label=f"{name} — {roc_auc_score(y[m], s[m]):.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="coin flip — 0.500")
ax[0].set_xlabel("False positive rate")
ax[0].set_ylabel("True positive rate")
ax[0].set_title("D-SCRIPT ROC by split")
ax[0].legend(loc="lower right", fontsize=8)
ax[0].grid(alpha=.3)

bins = np.linspace(0, 1, 41)
ax[1].hist(s[c3][y[c3] == 0], bins=bins, alpha=.65, density=True, label="not interacting")
ax[1].hist(s[c3][y[c3] == 1], bins=bins, alpha=.65, density=True, label="interacting")
ax[1].axvline(THRESH, color="k", ls="--", lw=1, label="cut")
ax[1].set_xlabel("predicted probability")
ax[1].set_ylabel("density")
ax[1].set_title("Score separation on C3")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=.3)

fig.tight_layout()
plt.savefig(f"{RESULTS_DIR}/dscript_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Step 6 — Save
#
# The per-pair scores are saved alongside the table, because the comparison notebook in
# `2027/comparison/` needs them to put all three models side by side.

# %%
table.to_csv(f"{RESULTS_DIR}/dscript_metrics.csv")
df[["Protein1", "Protein2", "Label", "Split", "score"]].to_csv(
    f"{RESULTS_DIR}/dscript_pair_scores.csv", index=False)

summary = {
    "model": manifest["model"],
    "trained_by_us": False,
    "pretrained_on": manifest["pretrained_on"],
    "threshold": THRESH,
    "AUROC_C1": float(table.loc["C1", "AUROC"]),
    "AUROC_C2": float(table.loc["C2", "AUROC"]),
    "AUROC_C3": float(table.loc["C3", "AUROC"]),
    "AUROC_ALL": float(table.loc["ALL", "AUROC"]),
    "C1_minus_C3": float(gap),
    "training_overlap": manifest.get("training_overlap", {"checked": False}),
}
with open(f"{RESULTS_DIR}/dscript_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nsaved to {RESULTS_DIR}")
