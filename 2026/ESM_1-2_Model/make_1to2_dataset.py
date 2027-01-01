"""Build the 1:2 dataset (merged_interactions_1to2.tsv) from merged_interactions.tsv.

You do NOT need to run this to use the 1:2 model: merged_interactions_1to2.tsv is already
built. This script exists so the file can be rebuilt exactly, and so it is clear how the
extra negatives were made.

What it does
------------
1. Keeps all 50,000 original pairs (25,000 positive + 25,000 negative), unchanged.
2. Adds 25,000 new negative pairs, giving 1 positive : 2 negatives (75,000 pairs).
   Each new negative is two proteins drawn uniformly at random from the 18,179 proteins
   already in the file. Self-pairs and any pair already in the file (in either order) are
   rejected, so a known interaction can never become a negative and nothing is duplicated.
3. Writes the result with one extra column, `Generated` (False = original, True = new).

The random seed is fixed, so every run produces the same file, byte for byte.

Usage
-----
    python make_1to2_dataset.py merged_interactions.tsv merged_interactions_1to2.tsv

Needs: numpy, pandas.
"""
import sys

import numpy as np
import pandas as pd

NEG_RATIO = 2      # negatives per positive
NEG_SEED = 2024    # fixed, so the file is reproducible


def build(original: pd.DataFrame) -> pd.DataFrame:
    # Unique proteins, in order of first appearance (same order the notebook uses).
    prot = pd.concat([
        original[["Protein1", "Sequence1"]].rename(columns={"Protein1": "id", "Sequence1": "seq"}),
        original[["Protein2", "Sequence2"]].rename(columns={"Protein2": "id", "Sequence2": "seq"}),
    ])
    proteins = prot.drop_duplicates("id").reset_index(drop=True)
    all_ids = proteins["id"].to_numpy()
    seq_of = dict(zip(proteins["id"], proteins["seq"]))

    n_pos = int((original.Label == 1).sum())
    n_neg = int((original.Label == 0).sum())
    n_new = NEG_RATIO * n_pos - n_neg

    rng = np.random.default_rng(NEG_SEED)
    known = {frozenset(p) for p in zip(original.Protein1, original.Protein2)}
    new_pairs = []
    while len(new_pairs) < n_new:
        a = rng.choice(all_ids, size=n_new)
        b = rng.choice(all_ids, size=n_new)
        for p1, p2 in zip(a, b):
            key = frozenset((p1, p2))
            if p1 == p2 or key in known:
                continue
            known.add(key)
            new_pairs.append((p1, p2))
            if len(new_pairs) == n_new:
                break

    gen = pd.DataFrame(new_pairs, columns=["Protein1", "Protein2"])
    gen["Sequence1"] = gen.Protein1.map(seq_of)
    gen["Sequence2"] = gen.Protein2.map(seq_of)
    gen["Label"] = 0
    gen["Generated"] = True

    out = original.copy()
    out["Generated"] = False
    return pd.concat([out, gen], ignore_index=True)


def main(src: str, dst: str) -> None:
    original = pd.read_csv(src, sep="\t")
    df = build(original)

    # Sanity checks.
    assert len({frozenset(p) for p in zip(df.Protein1, df.Protein2)}) == len(df), "duplicate pair"
    assert (df.Protein1 != df.Protein2).all(), "self-pair"
    assert df.Sequence1.notna().all() and df.Sequence2.notna().all(), "missing sequence"

    df.to_csv(dst, sep="\t", index=False, lineterminator="\r\n")
    c = df.Label.value_counts()
    print(f"wrote {dst}: {len(df):,} pairs | {c[1]:,} positive | {c[0]:,} negative "
          f"| ratio 1:{c[0] / c[1]:.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python make_1to2_dataset.py <merged_interactions.tsv> <output.tsv>")
    main(sys.argv[1], sys.argv[2])
