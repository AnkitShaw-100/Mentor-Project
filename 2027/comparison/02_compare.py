# %% [markdown]
# # Comparison — ESM-2 (nothing trained) vs D-SCRIPT vs TUnA
#
# No GPU and no model. This reads the score files the other notebooks wrote and puts all
# three on the same 8,628 pairs, the same three splits, and the same table.
#
# **What is actually being compared.** Two of these models were trained on protein
# interactions and one was not. That is not a flaw in the comparison, it is the question:
# the ESM-2 notebooks reach 0.609 on C3 with zero trained parameters, and this is where it
# is established whether the trained models clear that floor, and by how much.
#
# **The part to read carefully.** D-SCRIPT and TUnA were both trained on *human* protein
# interactions, and this dataset is human. If their training sets contain these proteins —
# or these exact pairs — then part of whatever advantage they show is recall, not skill.
# `01_run_dscript.ipynb` measures that overlap where the training pairs are published, and
# this notebook prints it beside the scores. **A number without that context is not a
# result.**
#
# **C3 is the headline.** It is the only split where both proteins are unseen.
# Run whichever of the three you have — missing models are skipped with a note.

# %% [markdown]
# ## Step 1 — Load what exists

# %%
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from google.colab import drive
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, matthews_corrcoef,
                             roc_auc_score, roc_curve)

drive.mount("/content/drive")

BASE = "/content/drive/MyDrive/ppi_2027"
RESULTS_DIR = f"{BASE}/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

import urllib.request

SUB_URL = ("https://raw.githubusercontent.com/AnkitShaw-100/Mentor-Project/"
           "main/2027/comparison/comparison_subset.tsv")
if not os.path.exists("/content/comparison_subset.tsv"):
    urllib.request.urlretrieve(SUB_URL, "/content/comparison_subset.tsv")
sub = pd.read_csv("/content/comparison_subset.tsv", sep="\t")

SCORES = {}
NOTES = {}

for label, fn, summ in [
    ("D-SCRIPT", "dscript_pair_scores.csv", "dscript_summary.json"),
    ("TUnA", "tuna_pair_scores.csv", "tuna_summary.json"),
]:
    path = f"{RESULTS_DIR}/{fn}"
    if not os.path.exists(path):
        print(f"{label:<10} not found — skipping (run its 02_results.ipynb)")
        continue
    d = pd.read_csv(path)
    SCORES[label] = sub.merge(d[["Protein1", "Protein2", "score"]],
                              on=["Protein1", "Protein2"], how="left")
    sp = f"{RESULTS_DIR}/{summ}"
    NOTES[label] = json.load(open(sp)) if os.path.exists(sp) else {}
    print(f"{label:<10} loaded — {d.score.notna().sum():,} scores")

# %% [markdown]
# ## Step 2 — ESM-2, recomputed on this subset
#
# The ESM-2 notebook saves summary tables, not a score per pair, so the scores are rebuilt
# here from the cached embeddings. That is cheap — it is arithmetic on vectors that already
# exist, and nothing is trained.
#
# All twelve measures are computed, as in `2027/esm/02_use_cache.ipynb`, and two are
# carried into the comparison:
#
# - **cosine (mean)** — the neutral default, chosen before seeing any result.
# - **the best of the twelve on C3** — chosen *after* seeing the result, so it flatters
#   ESM-2 slightly. It is reported because it is the fairest ceiling for the
#   zero-training approach, and labelled so the advantage is visible.

# %%
CACHE_PATH = f"{BASE}/cache/esm2_650M_meanmax.npz"

if not os.path.exists(CACHE_PATH):
    print(f"no ESM-2 cache at {CACHE_PATH} — skipping (run 2027/esm/01_build_cache.ipynb)")
else:
    cached = np.load(CACHE_PATH, allow_pickle=True)
    ids = cached["ids"]
    MEAN = {p: v for p, v in zip(ids, cached["mean"].astype(np.float32))}
    MAX = {p: v for p, v in zip(ids, cached["max"].astype(np.float32))}

    REPS = {"mean": MEAN, "max": MAX,
            "mean+max": {p: np.concatenate([MEAN[p], MAX[p]]) for p in ids}}

    def pair_matrix(rep):
        a = np.stack([rep[p] for p in sub.Protein1])
        b = np.stack([rep[p] for p in sub.Protein2])
        return a, b

    MEASURES = {
        "cosine": lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1)
                                                 * np.linalg.norm(b, axis=1) + 1e-9),
        "dot": lambda a, b: (a * b).sum(1),
        "-euclidean": lambda a, b: -np.linalg.norm(a - b, axis=1),
        "-manhattan": lambda a, b: -np.abs(a - b).sum(1),
    }

    y = sub.Label.to_numpy()
    c3 = (sub.Split == "C3").to_numpy()
    esm_all = {}
    for rname, rep in REPS.items():
        a, b = pair_matrix(rep)
        for mname, fn in MEASURES.items():
            esm_all[f"{mname} ({rname})"] = fn(a, b)

    ranked = sorted(esm_all, key=lambda k: roc_auc_score(y[c3], esm_all[k][c3]),
                    reverse=True)
    print("ESM-2 zero-training, all twelve on C3:")
    for k in ranked:
        print(f"  {k:<22} {roc_auc_score(y[c3], esm_all[k][c3]):.4f}")

    best = ranked[0]
    SCORES["ESM-2 cosine\n(nothing trained)"] = sub.assign(score=esm_all["cosine (mean)"])
    SCORES[f"ESM-2 best of 12\n({best}, picked on C3)"] = sub.assign(score=esm_all[best])
    print(f"\nneutral default : cosine (mean)")
    print(f"best on C3      : {best}")

# %% [markdown]
# ## Step 3 — The comparison table
#
# AUROC per split for every model, plus the **C1 − C3 gap**.
#
# The gap is the most informative column. A model that has truly learned something about
# binding should score similarly whether or not it recognises the proteins. A model that
# has memorised which proteins are popular scores far better on C1 than on C3. The
# zero-training rows have nothing to memorise, so their gap should sit near zero — which
# also serves as a check that the splits themselves are built correctly.

# %%
y = sub.Label.to_numpy()
rows = []
for label, d in SCORES.items():
    if d.score.isna().any():
        print(f"{label}: {int(d.score.isna().sum())} pairs unscored — excluded")
        continue
    s = d.score.to_numpy(dtype=float)
    r = {"model": label.replace("\n", " ")}
    for name in ["C1", "C2", "C3"]:
        m = (sub.Split == name).to_numpy()
        r[f"AUROC {name}"] = roc_auc_score(y[m], s[m])
    r["AUROC ALL"] = roc_auc_score(y, s)
    r["C1 - C3"] = r["AUROC C1"] - r["AUROC C3"]
    rows.append(r)

table = pd.DataFrame(rows).sort_values("AUROC C3", ascending=False).reset_index(drop=True)
print(table.round(4).to_string(index=False))

# %% [markdown]
# ## Step 4 — C3 in detail
#
# Threshold-dependent numbers for the headline split. Each model is cut at the point that
# predicts as many positives as the split actually contains, so none of them is handed an
# advantage by a lucky threshold — D-SCRIPT and TUnA emit probabilities and ESM-2 emits a
# similarity, which are not comparable at a fixed 0.5.

# %%
c3 = (sub.Split == "C3").to_numpy()
det = []
for label, d in SCORES.items():
    if d.score.isna().any():
        continue
    s = d.score.to_numpy(dtype=float)[c3]
    yy = y[c3]
    cut = np.quantile(s, 1 - yy.mean())
    pred = (s >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
    det.append({
        "model": label.replace("\n", " "),
        "AUROC": roc_auc_score(yy, s),
        "AUPRC": average_precision_score(yy, s),
        "Accuracy": accuracy_score(yy, pred),
        "Recall": tp / (tp + fn) if (tp + fn) else np.nan,
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "MCC": matthews_corrcoef(yy, pred),
    })

detail = pd.DataFrame(det).sort_values("AUROC", ascending=False).reset_index(drop=True)
print(f"C3 only — {int(c3.sum()):,} pairs, each model cut at its own prevalence-matched threshold\n")
print(detail.round(4).to_string(index=False))

# %% [markdown]
# ## Step 5 — Training overlap
#
# What the trained models had already seen. Read the table above through this.

# %%
any_note = False
for label, note in NOTES.items():
    ov = note.get("training_overlap", {})
    print(f"{label}:")
    print(f"  trained on : {note.get('pretrained_on', 'unknown')}")
    if ov.get("checked"):
        any_note = True
        pr = ov["subset_proteins_seen_in_training"] / ov["subset_proteins_total"]
        print(f"  of our {ov['subset_proteins_total']:,} proteins it had already seen "
              f"{ov['subset_proteins_seen_in_training']:,} ({pr:.1%})")
        print(f"  exact pairs of ours in its training set: "
              f"{ov['subset_pairs_seen_in_training']:,}")
    else:
        print("  overlap NOT measured — its training pairs were not published or "
              "could not be fetched")
    print()

print("ESM-2 (nothing trained):")
print("  trained on : nothing here. The encoder never saw an interaction label,")
print("               and no parameters were fitted on this dataset.\n")

if not any_note:
    print("No overlap could be measured, so treat every trained model's lead as an "
          "upper bound on its real ability.")

# %% [markdown]
# ## Step 6 — Plots

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))

for label, d in SCORES.items():
    if d.score.isna().any():
        continue
    s = d.score.to_numpy(dtype=float)
    fpr, tpr, _ = roc_curve(y[c3], s[c3])
    ax[0].plot(fpr, tpr, lw=1.7,
               label=f"{label.replace(chr(10), ' ')} — {roc_auc_score(y[c3], s[c3]):.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="coin flip — 0.500")
ax[0].set_xlabel("False positive rate")
ax[0].set_ylabel("True positive rate")
ax[0].set_title(f"ROC on C3 — both proteins unseen ({int(c3.sum()):,} pairs)")
ax[0].legend(loc="lower right", fontsize=7.5)
ax[0].grid(alpha=.3)

w = 0.8 / max(len(table), 1)
x = np.arange(3)
for i, r in table.iterrows():
    ax[1].bar(x + i * w, [r["AUROC C1"], r["AUROC C2"], r["AUROC C3"]],
              width=w, label=r["model"])
ax[1].axhline(0.5, color="k", ls="--", lw=1)
ax[1].text(2.45, 0.505, "coin flip", fontsize=7.5, va="bottom", ha="right")
ax[1].set_xticks(x + w * (len(table) - 1) / 2)
ax[1].set_xticklabels(["C1\nboth seen", "C2\none unseen", "C3\nboth unseen"])
ax[1].set_ylabel("AUROC")
ax[1].set_ylim(0.4, 1.0)
ax[1].set_title("The gap between splits is the memorisation")
ax[1].legend(fontsize=7.5)
ax[1].grid(alpha=.3, axis="y")

fig.tight_layout()
plt.savefig(f"{RESULTS_DIR}/comparison_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Step 7 — Save

# %%
table.to_csv(f"{RESULTS_DIR}/comparison_auroc.csv", index=False)
detail.to_csv(f"{RESULTS_DIR}/comparison_c3_detail.csv", index=False)

summary = {
    "pairs": int(len(sub)),
    "split_sizes": sub.Split.value_counts().to_dict(),
    "models": table.to_dict("records"),
    "best_on_C3": table.iloc[0]["model"] if len(table) else None,
    "caveat": ("D-SCRIPT and TUnA were trained on human PPI; this dataset is human, so "
               "their lead may include pairs or proteins they were trained on. The ESM-2 "
               "rows fit no parameters on this dataset."),
}
with open(f"{RESULTS_DIR}/comparison_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nsaved to {RESULTS_DIR}")
