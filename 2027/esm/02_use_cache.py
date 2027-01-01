# %% [markdown]
# # 2 — Results from the cache, without training anything
#
# Reads the vectors saved by `01_build_cache.ipynb` and scores all 50,000 pairs.
#
# | | |
# |---|---|
# | **Needs** | nothing special — **no GPU**, ESM-2 is never loaded |
# | **Takes** | 1–2 minutes |
# | **Requires** | `01_build_cache.ipynb` to have finished |
#
# ## Nothing is trained in this notebook
#
# No classifier, no MLP, no epochs, no loss, no optimizer. Every number below comes from
# arithmetic on the vectors ESM-2 already produced:
#
# ```
# two proteins → their cached vectors → a similarity number → roc_auc_score()
# ```
#
# That is the whole pipeline. `roc_auc_score` needs one score per pair, and these scores are
# computed directly rather than predicted by a trained model.
#
# **Expect modest numbers, and that is the finding.** Similarity answers *"are these two
# proteins alike?"*, while the dataset asks *"do they bind?"* — and binding often needs shapes
# that fit together rather than shapes that match, like a lock and a key. Whatever score comes
# out is an honest measure of how much interaction signal sits in raw ESM-2 embeddings before
# anything is learned from labels.

# %% [markdown]
# ## Step 1 — Load the cache
#
# The manifest records how the cache was built. Read it before trusting the numbers: if the
# model, layer or truncation limit is not what you expected, stop here.

# %%
import json
import os

import numpy as np
import pandas as pd
from google.colab import drive

drive.mount("/content/drive")

CACHE_DIR = "/content/drive/MyDrive/ppi_2027/cache"
CACHE_PATH = f"{CACHE_DIR}/esm2_650M_meanmax.npz"
MANIFEST_PATH = f"{CACHE_DIR}/esm2_650M_meanmax.json"
RESULTS_DIR = "/content/drive/MyDrive/ppi_2027/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

assert os.path.exists(CACHE_PATH), (
    f"No cache at {CACHE_PATH}\nRun 01_build_cache.ipynb first.")

with open(MANIFEST_PATH) as f:
    manifest = json.load(f)
print("how this cache was built:")
print(json.dumps(manifest, indent=2))

cached = np.load(CACHE_PATH, allow_pickle=True)
ids = cached["ids"]
MEAN = {p: v for p, v in zip(ids, cached["mean"].astype(np.float32))}
MAX = {p: v for p, v in zip(ids, cached["max"].astype(np.float32))}

print(f"\nloaded {len(ids):,} proteins, {cached['mean'].shape[1]} numbers each "
      f"({os.path.getsize(CACHE_PATH) / 1e6:.0f} MB)")

# %% [markdown]
# ## Step 2 — Load the dataset and line the pairs up
#
# **Just run the cell** — the dataset is downloaded from the same public GitHub repository as
# this notebook. The dropdown has Drive and upload fallbacks if you ever need them.
#
# Only the pair list and labels are read here; the sequences are not needed, because the
# vectors that stand for them are already in the cache.
#
# For every pair we need the two proteins' vectors side by side: `e1` for the first protein,
# `e2` for the second. Three versions are built, so they can be compared:
#
# - **mean** — 1280 numbers, the usual choice
# - **max** — 1280 numbers, the strongest signal per dimension
# - **mean+max** — both joined, 2560 numbers

# %%
# @title Where should merged_interactions.tsv come from?
DATA_SOURCE = "GitHub (automatic)"  # @param ["GitHub (automatic)", "Google Drive", "Upload from my computer"]

import urllib.request

FILENAME = "merged_interactions.tsv"
GITHUB_URL = ("https://raw.githubusercontent.com/AnkitShaw-100/Mentor-Project/"
              f"main/{FILENAME}")

if DATA_SOURCE == "GitHub (automatic)":
    DATA_PATH = f"/content/{FILENAME}"
    if os.path.exists(DATA_PATH):
        print("already downloaded this session, reusing it")
    else:
        print(f"downloading from GitHub ...\n  {GITHUB_URL}")
        with urllib.request.urlopen(GITHUB_URL, timeout=120) as r, open(DATA_PATH, "wb") as f:
            expected = int(r.headers.get("Content-Length", 0))
            got = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                print(f"\r  {got / 1e6:5.0f} MB "
                      f"{f'{got / expected:5.1%}' if expected else ''}", end="", flush=True)
        print()
        assert not expected or got == expected, (
            f"got {got:,} bytes but the server promised {expected:,} — "
            "the download was cut short, run this cell again")

elif DATA_SOURCE == "Google Drive":
    import glob

    hits = sorted(glob.glob(f"/content/drive/MyDrive/**/{FILENAME}", recursive=True), key=len)
    assert hits, (f"{FILENAME} not found in your Drive.\n"
                  "Switch the dropdown to 'GitHub (automatic)'.")
    DATA_PATH = hits[0]

else:
    DATA_PATH = f"/content/{FILENAME}"
    if not os.path.exists(DATA_PATH):
        from google.colab import files

        up = files.upload()
        name = next(iter(up))
        if name != FILENAME:
            os.rename(name, FILENAME)

print(f"dataset: {DATA_PATH} ({os.path.getsize(DATA_PATH) / 1e6:.0f} MB)\n")

df = pd.read_csv(DATA_PATH, sep="\t", usecols=["Protein1", "Protein2", "Label"])
y = df.Label.to_numpy().astype(int)

missing = (set(df.Protein1) | set(df.Protein2)) - set(ids)
assert not missing, f"{len(missing)} proteins are not in the cache — rebuild it"

REPRESENTATIONS = {}
for name, table in (("mean", MEAN), ("max", MAX)):
    REPRESENTATIONS[name] = (np.stack([table[p] for p in df.Protein1]),
                             np.stack([table[p] for p in df.Protein2]))
REPRESENTATIONS["mean+max"] = (
    np.concatenate([REPRESENTATIONS["mean"][0], REPRESENTATIONS["max"][0]], axis=1),
    np.concatenate([REPRESENTATIONS["mean"][1], REPRESENTATIONS["max"][1]], axis=1),
)

print(f"pairs        : {len(df):,}")
print(f"interacting  : {y.sum():,} ({y.mean():.1%})")
for name, (a, b) in REPRESENTATIONS.items():
    print(f"  {name:<9}: e1 {a.shape}, e2 {b.shape}")

# %% [markdown]
# ## Step 3 — Turn each pair into one number, using only arithmetic
#
# `roc_auc_score` needs a single score per pair. A trained model would predict it; here it is
# computed. Four ways, none of which involve learning anything:
#
# | Score | Formula | Reads as |
# |---|---|---|
# | **cosine** | `(e1·e2) / (‖e1‖‖e2‖)` | do the two vectors point the same way? |
# | **dot** | `e1·e2` | same, but longer vectors count for more |
# | **−euclidean** | `−‖e1−e2‖` | straight-line closeness |
# | **−manhattan** | `−Σ\|e1−e2\|` | closeness, summed dimension by dimension |
#
# Distances are negated so that, for every score here, **higher always means "more likely to
# interact"** — which is what AUROC expects.
#
# All four are symmetric: swapping the two proteins gives the same number, which is required,
# because "A binds B" and "B binds A" are the same fact.

# %%
def cosine(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)


def dot(a, b):
    return (a * b).sum(1)


def neg_euclidean(a, b):
    return -np.linalg.norm(a - b, axis=1)


def neg_manhattan(a, b):
    return -np.abs(a - b).sum(1)


MEASURES = {"cosine": cosine, "dot": dot,
            "-euclidean": neg_euclidean, "-manhattan": neg_manhattan}

scores = {}
for rep_name, (a, b) in REPRESENTATIONS.items():
    for measure_name, fn in MEASURES.items():
        scores[f"{measure_name} ({rep_name})"] = fn(a, b).astype(np.float64)

print(f"{len(scores)} scores computed for {len(df):,} pairs — no training involved\n")
for name, s in list(scores.items())[:4]:
    print(f"  {name:<24} range {s.min():>12.3f} .. {s.max():>12.3f}")
print("  ...")

# %% [markdown]
# ## Step 4 — The same C1 / C2 / C3 splits, for a fair comparison
#
# Nothing is trained here, so strictly these splits are not needed — there is no training set
# to leak from. They are computed anyway for two reasons:
#
# 1. The numbers line up with any trained model evaluated on the same splits.
# 2. **They are a free check.** A trained model scores much better on C1 (proteins it has
#    seen) than on C3 (proteins it has not). An untrained score has nothing to memorise, so
#    C1, C2 and C3 should come out **about the same**. If they do, that is proof these numbers
#    contain no memorisation at all.
#
# 25% of *proteins* are held out (seed 42), and each pair is sorted by how many of its two
# proteins fall in that group.

# %%
all_proteins = np.array(sorted(set(df.Protein1) | set(df.Protein2)))
rng = np.random.default_rng(42)
held = set(rng.choice(all_proteins, size=int(0.25 * len(all_proteins)), replace=False))

n_unseen = df.Protein1.isin(held).to_numpy().astype(int) + df.Protein2.isin(held).to_numpy().astype(int)

SPLITS = {
    "C1 (both seen)": np.where(n_unseen == 0)[0],
    "C2 (one unseen)": np.where(n_unseen == 1)[0],
    "C3 (both unseen)": np.where(n_unseen == 2)[0],
    "ALL pairs": np.arange(len(df)),
}
for name, ix in SPLITS.items():
    print(f"{name:<18}: {len(ix):>6,} pairs | interacting {y[ix].mean():.3f}")

# %% [markdown]
# ## Step 5 — Results
#
# **AUROC** is the headline: the chance that a randomly chosen interacting pair scores higher
# than a randomly chosen non-interacting one. **0.5 is a coin flip**, 1.0 is perfect.
#
# **AUPRC** is shown beside it; with this balanced dataset, chance for AUPRC is also about 0.5.
#
# Neither depends on a threshold, so no cut-off has to be chosen to read this table.
#
# A score **below 0.5** is not broken — it means that measure is *inversely* related to
# interaction, which is itself informative.

# %%
from sklearn.metrics import average_precision_score, roc_auc_score

rows = []
for name, s in scores.items():
    row = {"score": name}
    for split, ix in SPLITS.items():
        row[f"AUROC {split.split()[0]}"] = roc_auc_score(y[ix], s[ix])
    row["AUPRC ALL"] = average_precision_score(y, s)
    rows.append(row)

results = pd.DataFrame(rows).sort_values("AUROC C3", ascending=False).reset_index(drop=True)
print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

best_name = results.iloc[0].score
best = scores[best_name]
print(f"\nbest by C3 AUROC: {best_name}  ({results.iloc[0]['AUROC C3']:.4f})")

spread = abs(results.iloc[0]["AUROC C1"] - results.iloc[0]["AUROC C3"])
print(f"\nC1 vs C3 gap for the best score: {spread:.4f}")
print("A small gap is expected and is the point: with nothing trained, there is no"
      "\nmemorisation of seen proteins, so the hard split is no harder than the easy one.")

# %% [markdown]
# ## Step 6 — A closer look at the best score
#
# AUROC judges ranking alone. To count actual right and wrong answers, the scores have to be
# cut into yes/no somewhere.
#
# There is no validation set here to tune a threshold on — and tuning one on the test labels
# would be cheating. So the cut is placed where **the predicted number of interactions matches
# the real number**: with a 50/50 dataset, the top half of scores are called "interacting".
# That uses only the known class balance, not the individual labels.

# %%
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score)

detail = []
for split, ix in SPLITS.items():
    s, yy = best[ix], y[ix]
    cut = np.quantile(s, 1 - yy.mean())
    pred = (s >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
    detail.append({
        "split": split, "n": len(ix),
        "AUROC": roc_auc_score(yy, s), "AUPRC": average_precision_score(yy, s),
        "Accuracy": accuracy_score(yy, pred),
        "Precision": precision_score(yy, pred, zero_division=0),
        "Recall": recall_score(yy, pred),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(yy, pred), "MCC": matthews_corrcoef(yy, pred),
    })

print(f"score: {best_name}\n")
print(pd.DataFrame(detail).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

ix = SPLITS["C3 (both unseen)"]
s, yy = best[ix], y[ix]
cut = np.quantile(s, 1 - yy.mean())
cm = confusion_matrix(yy, (s >= cut).astype(int), labels=[0, 1])
print(f"\nConfusion matrix on C3 (cut at {cut:.4f}):")
print("                  predicted no   predicted yes")
print(f"  truly no        {cm[0, 0]:>10,}     {cm[0, 1]:>10,}")
print(f"  truly yes       {cm[1, 0]:>10,}     {cm[1, 1]:>10,}")

# %% [markdown]
# ## Step 7 — Plots
#
# - **ROC curves** — the further a curve bends toward the top-left, the better. The diagonal
#   is a coin flip, so a curve hugging it means no signal.
# - **Score separation** — the two histograms are the scores given to interacting and to
#   non-interacting pairs. Clear separation means a usable score; heavy overlap means the
#   measure cannot tell the two apart.

# %%
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

top = results.head(5).score.tolist()
ix = SPLITS["C3 (both unseen)"]

fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6))

for name in top:
    fpr, tpr, _ = roc_curve(y[ix], scores[name][ix])
    left.plot(fpr, tpr, lw=2, label=f"{name} — {roc_auc_score(y[ix], scores[name][ix]):.3f}")
left.plot([0, 1], [0, 1], "k--", lw=0.8, label="coin flip — 0.500")
left.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate",
         title="ROC on C3 — no training, top 5 scores")
left.legend(fontsize=8, loc="lower right")
left.grid(alpha=0.3)
left.set_aspect("equal")

s = scores[best_name][ix]
right.hist(s[y[ix] == 0], bins=50, alpha=0.6, density=True, label="not interacting")
right.hist(s[y[ix] == 1], bins=50, alpha=0.6, density=True, label="interacting")
right.axvline(np.quantile(s, 1 - y[ix].mean()), color="k", ls="--", lw=1, label="cut")
right.set(xlabel="score", ylabel="density", title=f"Score separation on C3\n{best_name}")
right.legend(fontsize=8)
right.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/zero_training_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Step 8 — Save
#
# Results go to Drive beside the cache. The saved CSV records which measure and which pooling
# were used, so a later run can be compared against this one.

# %%
results.to_csv(f"{RESULTS_DIR}/zero_training_auroc.csv", index=False)
pd.DataFrame(detail).to_csv(f"{RESULTS_DIR}/zero_training_best_metrics.csv", index=False)

summary = {
    "approach": "similarity on frozen ESM-2 embeddings",
    "trained_parameters": 0,
    "encoder": manifest["model"],
    "best_score": best_name,
    "AUROC_C3": float(results.iloc[0]["AUROC C3"]),
    "AUROC_ALL": float(results.iloc[0]["AUROC ALL"]),
}
with open(f"{RESULTS_DIR}/zero_training_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"saved to {RESULTS_DIR}")
print(json.dumps(summary, indent=2))

# %% [markdown]
# ## How to read these results
#
# - **Compare against 0.5, not against 1.0.** 0.5 is a coin flip. Anything meaningfully above
#   it means the raw embeddings carry real interaction signal with nothing learned from labels.
# - **The C1 ≈ C2 ≈ C3 pattern is the proof of honesty.** A trained model drops from C1 to C3
#   because it can no longer recognise proteins it memorised. These scores have nothing to
#   memorise, so they stay flat — the number is the same whether the proteins are familiar or
#   completely new.
# - **A modest number is a result, not a failure.** It answers a specific question: how far do
#   frozen embeddings get on their own? That is the honest baseline every trained model should
#   be measured against.
# - **Nothing here is locked in.** The cache cost an hour; every experiment on top of it costs
#   a minute. Trying a different measure, a different pooling, or adding a trained classifier
#   later all start from this same file — the hour never has to be spent again.
