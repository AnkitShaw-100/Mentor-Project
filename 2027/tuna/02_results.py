# %% [markdown]
# # TUnA results
#
# No GPU and no model — this reads the score file `01_run_tuna.ipynb` wrote.
#
# Same three splits as everywhere else in this project. **C1** both proteins seen, **C2**
# one unseen, **C3** both unseen. For a trained model the C1-minus-C3 gap measures how much
# of its apparent skill is recognition of familiar proteins, and C3 is the honest headline.
#
# TUnA also returns an **uncertainty** per pair, so there is one section here that the
# D-SCRIPT and ESM-2 notebooks have no equivalent of: whether filtering out the pairs the
# model is unsure about actually buys accuracy on the rest.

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
SCORE_PATH = f"{BASE}/scores/tuna_scores.csv"
MANIFEST_PATH = f"{BASE}/scores/tuna_scores.json"
RESULTS_DIR = f"{BASE}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

assert os.path.exists(SCORE_PATH), f"No scores at {SCORE_PATH}\nRun 01_run_tuna.ipynb first."

with open(MANIFEST_PATH) as f:
    manifest = json.load(f)
print("how these scores were produced:")
print(json.dumps(manifest, indent=2))

# %% [markdown]
# ## Step 2 — Join the scores to the labels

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
    f"{int(df.score.isna().sum())} pairs have no score — run 01_run_tuna.ipynb again, "
    "it resumes from where it stopped")

y = df.Label.to_numpy()
s = df.score.to_numpy(dtype=float)
u = df.uncertainty.to_numpy(dtype=float)
print(f"\n{len(df):,} pairs scored")
print(df.groupby("Split").agg(pairs=("Label", "size"),
                              interacting=("Label", "mean"),
                              mean_score=("score", "mean"),
                              mean_uncertainty=("uncertainty", "mean")).to_string())

# %% [markdown]
# ## Step 3 — Metrics per split
#
# **AUROC** and **AUPRC** need no threshold. The rest do, and 0.5 is used because TUnA
# emits a calibrated probability, so that is its own natural cut rather than one tuned to
# flatter the result here.
#
# **Specificity** is TN/(TN+FP): of the pairs that truly do not interact, how many were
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
    m = (df.Split == name).to_numpy() if name != "ALL" else np.ones(len(df), bool)
    rows[name] = metrics(y[m], s[m])

table = pd.DataFrame(rows).T
print(table.round(4).to_string())

gap = table.loc["C1", "AUROC"] - table.loc["C3", "AUROC"]
print(f"\nC1 - C3 AUROC gap: {gap:+.4f}")
print("A large positive gap means the model leans on proteins it already knows.")

# %% [markdown]
# ## Step 4 — Confusion matrix on C3

# %%
c3 = (df.Split == "C3").to_numpy()
cm = confusion_matrix(y[c3], (s[c3] >= THRESH).astype(int), labels=[0, 1])
print(f"Confusion matrix on C3 (cut at {THRESH}):\n")
print(pd.DataFrame(cm, index=["truly no", "truly yes"],
                   columns=["predicted no", "predicted yes"]).to_string())

# %% [markdown]
# ## Step 5 — Does the uncertainty earn its keep?
#
# This is TUnA's distinctive claim: that it knows when it does not know. The test is to
# throw away the least confident pairs and see whether accuracy on what is left goes up.
# If it stays flat, the uncertainty is decoration.
#
# Measured on C3, where the model has no familiar proteins to fall back on.

# %%
order = np.argsort(u[c3])
y3, s3 = y[c3][order], s[c3][order]
keep_fracs = [1.0, 0.9, 0.75, 0.5, 0.25]
rows_u = []
for kf in keep_fracs:
    n = int(len(y3) * kf)
    yy, ss = y3[:n], s3[:n]
    rows_u.append({
        "keep most confident": f"{kf:.0%}",
        "pairs": n,
        "Accuracy": accuracy_score(yy, (ss >= THRESH).astype(int)),
        "AUROC": roc_auc_score(yy, ss) if len(set(yy)) > 1 else float("nan"),
    })
conf = pd.DataFrame(rows_u)
print(conf.round(4).to_string(index=False))
print("\nAccuracy rising as the unsure pairs are dropped means the uncertainty is real.")

# %% [markdown]
# ## Step 6 — Plots

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

for name in ["C1", "C2", "C3"]:
    m = (df.Split == name).to_numpy()
    fpr, tpr, _ = roc_curve(y[m], s[m])
    ax[0].plot(fpr, tpr, lw=1.6, label=f"{name} — {roc_auc_score(y[m], s[m]):.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="coin flip — 0.500")
ax[0].set_xlabel("False positive rate")
ax[0].set_ylabel("True positive rate")
ax[0].set_title("TUnA ROC by split")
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

ax[2].plot([float(r["keep most confident"].rstrip("%")) for r in rows_u],
           [r["Accuracy"] for r in rows_u], "o-", lw=1.6)
ax[2].set_xlabel("% of C3 kept (most confident first)")
ax[2].set_ylabel("accuracy")
ax[2].set_title("Accuracy against confidence filtering")
ax[2].invert_xaxis()
ax[2].grid(alpha=.3)

fig.tight_layout()
plt.savefig(f"{RESULTS_DIR}/tuna_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Step 7 — Save

# %%
table.to_csv(f"{RESULTS_DIR}/tuna_metrics.csv")
conf.to_csv(f"{RESULTS_DIR}/tuna_confidence.csv", index=False)
df[["Protein1", "Protein2", "Label", "Split", "score", "uncertainty"]].to_csv(
    f"{RESULTS_DIR}/tuna_pair_scores.csv", index=False)

summary = {
    "model": manifest["model"],
    "trained_by_us": False,
    "pretrained_on": manifest["pretrained_on"],
    "encoder": manifest["encoder"],
    "threshold": THRESH,
    "AUROC_C1": float(table.loc["C1", "AUROC"]),
    "AUROC_C2": float(table.loc["C2", "AUROC"]),
    "AUROC_C3": float(table.loc["C3", "AUROC"]),
    "AUROC_ALL": float(table.loc["ALL", "AUROC"]),
    "C1_minus_C3": float(gap),
}
with open(f"{RESULTS_DIR}/tuna_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nsaved to {RESULTS_DIR}")
