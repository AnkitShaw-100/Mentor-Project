"""Build the fixed evaluation subset that D-SCRIPT, TUnA and ESM-2 are all scored on.

All of C3 plus an equal-sized random sample of C1 and C2, so the three splits have the
same number of pairs and the C1-vs-C3 gap can be read straight off the table.

Writes only Protein1/Protein2/Label/Split. Sequences are not duplicated here; every
notebook already downloads merged_interactions.tsv and joins on the protein id.
"""
import sys

import numpy as np
import pandas as pd

TSV, OUT = sys.argv[1], sys.argv[2]
SEED = 42          # same rule as the ESM notebooks
SAMPLE_SEED = 7    # only for choosing which C1/C2 pairs to keep

lengths, rows = {}, []
for ch in pd.read_csv(TSV, sep="\t", chunksize=5000):
    for a, b, sa, sb, lab in ch.itertuples(index=False):
        lengths.setdefault(a, len(sa))
        lengths.setdefault(b, len(sb))
        rows.append((a, b, lab))

df = pd.DataFrame(rows, columns=["Protein1", "Protein2", "Label"])
ids = np.array(sorted(lengths))

rng = np.random.default_rng(SEED)
held = set(rng.choice(ids, size=int(0.25 * len(ids)), replace=False))
n_unseen = df.Protein1.isin(held).astype(int) + df.Protein2.isin(held).astype(int)
df["Split"] = n_unseen.map({0: "C1", 1: "C2", 2: "C3"})

n_c3 = int((df.Split == "C3").sum())
pick = np.random.default_rng(SAMPLE_SEED)
parts = [df[df.Split == "C3"]]
for s in ("C1", "C2"):
    pool = df[df.Split == s]
    parts.append(pool.iloc[sorted(pick.choice(len(pool), n_c3, replace=False))])

sub = pd.concat(parts).sort_values(["Split", "Protein1", "Protein2"]).reset_index(drop=True)
sub.to_csv(OUT, sep="\t", index=False, lineterminator="\r\n")

prot = set(sub.Protein1) | set(sub.Protein2)
res_bb = sum(lengths[p] for p in prot)
res_esm = sum(min(lengths[p], 1022) for p in prot)

print(f"subset: {len(sub):,} pairs, {len(prot):,} unique proteins\n")
print(sub.groupby("Split").agg(pairs=("Label", "size"), pos_rate=("Label", "mean")).to_string())
print(f"\nlongest protein in subset : {max(lengths[p] for p in prot):,} residues")
print(f"total residues            : {res_bb:,}")
print(f"D-SCRIPT h5 if done at once (6165d f32) : {res_bb * 6165 * 4 / 1e9:7.1f} GB  "
      f"-> must be chunked")
print(f"TUnA .pt if done at once  (640d f32)    : {res_esm * 640 * 4 / 1e9:7.1f} GB")
print(f"\nwrote {OUT}")
