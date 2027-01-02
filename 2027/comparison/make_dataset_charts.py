"""Basic dataset charts + feasibility numbers for D-SCRIPT and TUnA.

Reads merged_interactions.tsv in chunks so it never holds every sequence in memory,
then writes four PNGs and prints the numbers the notebooks will need.
"""
import json
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TSV, OUTDIR = sys.argv[1], sys.argv[2]

# ---------------------------------------------------------------- chunked read
lengths = {}        # protein id -> sequence length
labels = []         # 0/1 per pair
pairs = []          # (id1, id2) per pair

for chunk in pd.read_csv(TSV, sep="\t", chunksize=5000):
    for a, b, sa, sb, lab in chunk.itertuples(index=False):
        lengths.setdefault(a, len(sa))
        lengths.setdefault(b, len(sb))
        pairs.append((a, b))
        labels.append(lab)

labels = np.array(labels)
n_pairs = len(labels)
ids = np.array(sorted(lengths))
L = np.array([lengths[i] for i in ids])
print(f"pairs {n_pairs:,} | unique proteins {len(ids):,}")

# ---------------------------------------------------------------- splits (same rule as the ESM notebook)
rng = np.random.default_rng(42)
held = set(rng.choice(ids, size=int(0.25 * len(ids)), replace=False))
p1 = np.array([p[0] for p in pairs])
p2 = np.array([p[1] for p in pairs])
n_unseen = np.isin(p1, list(held)).astype(int) + np.isin(p2, list(held)).astype(int)
SPLITS = {"C1\n(both seen)": n_unseen == 0,
          "C2\n(one unseen)": n_unseen == 1,
          "C3\n(both unseen)": n_unseen == 2}

# ---------------------------------------------------------------- degree + label-purity
deg = Counter()
pos_deg = Counter()
for (a, b), y in zip(pairs, labels):
    deg[a] += 1
    deg[b] += 1
    if y == 1:
        pos_deg[a] += 1
        pos_deg[b] += 1
degree = np.array([deg[i] for i in ids])
only_neg = sum(1 for i in ids if pos_deg[i] == 0)
only_pos = sum(1 for i in ids if pos_deg[i] == deg[i])

# ---------------------------------------------------------------- figures
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})

# 1. label balance + split sizes
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
counts = [int((labels == 0).sum()), int((labels == 1).sum())]
ax[0].bar(["not interacting", "interacting"], counts, color=["#6baed6", "#fd8d3c"], width=.6)
for i, c in enumerate(counts):
    ax[0].text(i, c, f"{c:,}\n{c/n_pairs:.0%}", ha="center", va="bottom")
ax[0].set_title(f"Label balance ({n_pairs:,} pairs)")
ax[0].set_ylim(0, max(counts) * 1.25)
ax[0].set_ylabel("pairs")

names = list(SPLITS)
sizes = [int(m.sum()) for m in SPLITS.values()]
rates = [labels[m].mean() if m.sum() else 0 for m in SPLITS.values()]
bars = ax[1].bar(names, sizes, color="#9ecae1", width=.6)
for b, s, r in zip(bars, sizes, rates):
    ax[1].text(b.get_x() + b.get_width() / 2, s, f"{s:,}\npos {r:.2f}", ha="center", va="bottom")
ax[1].set_title("Evaluation splits (25% of proteins held out, seed 42)")
ax[1].set_ylim(0, max(sizes) * 1.3)
ax[1].set_ylabel("pairs")
fig.tight_layout()
fig.savefig(f"{OUTDIR}/dataset_balance_splits.png", bbox_inches="tight")
plt.close(fig)

# 2. sequence length, with every model's cut-off marked
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.hist(L, bins=np.logspace(np.log10(max(L.min(), 1)), np.log10(L.max()), 70),
        color="#74c476", edgecolor="white", linewidth=.3)
ax.set_xscale("log")
cuts = [(512, "TUnA crop 512", "#d62728"),
        (1022, "ESM-2 cap 1022", "#1f77b4"),
        (1500, "TUnA prep filter 1500", "#ff7f0e")]
top = ax.get_ylim()[1]
for i, (x, lab, c) in enumerate(cuts):
    over = (L > x).mean()
    ax.axvline(x, color=c, ls="--", lw=1.2)
    ax.annotate(f"{lab}\n{over:.1%} longer", xy=(x, top * .97),
                xytext=(14, -14 - i * 30), textcoords="offset points",
                color=c, fontsize=7.5, va="top", ha="left",
                arrowprops=dict(arrowstyle="-", color=c, lw=.8, alpha=.6))
ax.set_xlabel("sequence length (residues, log scale)")
ax.set_ylabel("proteins")
ax.set_title(f"Protein length — {len(ids):,} unique proteins  "
             f"(median {int(np.median(L))}, max {L.max():,})")
fig.tight_layout()
fig.savefig(f"{OUTDIR}/dataset_lengths.png", bbox_inches="tight")
plt.close(fig)

# 3. degree distribution
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].hist(degree, bins=np.arange(.5, min(degree.max(), 40) + 1.5), color="#bcbddc",
           edgecolor="white", linewidth=.3)
ax[0].set_xlabel("pairs a protein appears in")
ax[0].set_ylabel("proteins")
ax[0].set_title(f"How often each protein is used (max {degree.max()})")

frac_pos = np.array([pos_deg[i] / deg[i] for i in ids])
ax[1].hist(frac_pos, bins=20, color="#fdae6b", edgecolor="white", linewidth=.3)
ax[1].set_xlabel("fraction of a protein's pairs that are positive")
ax[1].set_ylabel("proteins")
ax[1].set_title("Label purity per protein")
ax[1].text(.5, .92, f"only-negative: {only_neg:,} ({only_neg/len(ids):.1%})\n"
                    f"only-positive: {only_pos:,} ({only_pos/len(ids):.1%})",
           transform=ax[1].transAxes, ha="center", va="top", fontsize=8,
           bbox=dict(fc="white", alpha=.85, ec="0.7"))
fig.tight_layout()
fig.savefig(f"{OUTDIR}/dataset_degree.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- feasibility numbers
def gb(n_res, dim, bytes_per):
    return n_res * dim * bytes_per / 1e9

kept_1500 = L[L <= 1500]
res_all = int(np.minimum(L, 1022).sum())
res_1500 = int(kept_1500.sum())

stats = {
    "pairs": int(n_pairs),
    "positives": counts[1],
    "negatives": counts[0],
    "unique_proteins": len(ids),
    "length_median": int(np.median(L)),
    "length_mean": round(float(L.mean()), 1),
    "length_max": int(L.max()),
    "length_p95": int(np.percentile(L, 95)),
    "over_512": int((L > 512).sum()),
    "over_1022": int((L > 1022).sum()),
    "over_1500": int((L > 1500).sum()),
    "splits": {k.replace("\n", " "): {"pairs": s, "pos_rate": round(float(r), 3)}
               for k, s, r in zip(names, sizes, rates)},
    "degree_max": int(degree.max()),
    "degree_median": int(np.median(degree)),
    "proteins_only_in_negative_pairs": only_neg,
    "proteins_only_in_positive_pairs": only_pos,
    "tuna_per_residue_640d_float32_GB": round(gb(res_all, 640, 4), 1),
    "tuna_per_residue_640d_float16_GB": round(gb(res_all, 640, 2), 1),
    "tuna_after_1500_filter_float16_GB": round(gb(res_1500, 640, 2), 1),
    "tuna_proteins_kept_after_1500_filter": int((L <= 1500).sum()),
}
json.dump(stats, open(f"{OUTDIR}/dataset_stats.json", "w"), indent=2)

print(json.dumps(stats, indent=2))
print("\nwrote dataset_balance_splits.png, dataset_lengths.png, dataset_degree.png, dataset_stats.json")
