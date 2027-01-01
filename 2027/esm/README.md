# 2027 — ESM-2 650M, nothing trained

A fresh start. Nothing here imports from or depends on the 2026 models; the only
thing shared is `merged_interactions.tsv` in the repository root.

Both notebooks run in **Google Colab**. There is nothing to install or run
locally.

## The idea

The expensive step is turning proteins into vectors — about an hour on a GPU.
That result is saved to Google Drive once, and every experiment afterwards reads
the saved file instead of the model, so it finishes in a minute.

```
01_build_cache.ipynb     run once,  ~30–60 min,  needs a T4 GPU
      dataset → ESM-2 650M → mean + max pooling → Drive cache
                              ↓
               MyDrive/ppi_2027/cache/esm2_650M_meanmax.npz   (~93 MB)
                              ↓
02_use_cache.ipynb       run often, ~1–2 min,    no GPU needed
      cache → similarity scores → AUROC
```

## Notebooks

| File | What it does |
|---|---|
| `01_build_cache.ipynb` | Downloads ESM-2 650M, **proves the weights are genuine**, embeds all 18,179 proteins, saves the cache and a manifest to Drive |
| `02_use_cache.ipynb` | Loads the cache and scores all 50,000 pairs — no GPU, no model, no training |

The `.py` files beside them are the same notebooks in plain-text form, easier to
read in a diff or a code review. Run the `.ipynb` versions.

## How to run

1. Open `01_build_cache.ipynb` in Colab, set *Runtime → Change runtime type →
   **T4 GPU** → Save*, wait for it to reconnect, then **Run all**.
2. Open `02_use_cache.ipynb` and **Run all**. No GPU needed.

Nothing to upload: both notebooks download `merged_interactions.tsv` straight
from this repository, because it is public. The `Where should
merged_interactions.tsv come from?` dropdown in each notebook defaults to
**GitHub (automatic)**; switch it to **Google Drive** or **Upload from my
computer** only if you want to score a different file.

Step 6 of notebook 1 saves to Drive as it goes, so a disconnect costs seconds —
re-run the cells and it continues from where it stopped.

## Nothing is trained

No classifier, no MLP, no epochs, no loss function, no optimizer. ESM-2 is used
exactly as Meta released it, with its weights frozen, and each pair is turned
into a single number by arithmetic alone:

| Score | Reads as |
|---|---|
| cosine | do the two vectors point the same way? |
| dot | the same, but longer vectors count for more |
| −euclidean | straight-line closeness |
| −manhattan | closeness summed dimension by dimension |

Each is tried on mean pooling, max pooling, and both joined — twelve scores in
all, ranked by AUROC.

To be exact: ESM-2 *contains* feed-forward layers, as every transformer does.
The claim here is narrower and true — **we train nothing and add no classifier.**

## What to expect

Modest numbers, and that is the finding. Similarity answers *"are these two
proteins alike?"*, while the dataset asks *"do they bind?"* — and binding often
needs shapes that fit together rather than shapes that match. Whatever comes out
is an honest measure of how much interaction signal sits in raw ESM-2 embeddings
before anything is learned from labels.

A useful signature to look for: with nothing trained, **C1, C2 and C3 should
score about the same.** A trained model drops from C1 to C3 because it can no
longer recognise proteins it memorised; these scores have nothing to memorise, so
they stay flat.

## Why the model is verified before the long step

A truncated download still loads, and random weights still produce output of the
right shape — you would only notice hours later, from nonsense results. So Step 5
of notebook 1 runs two functional tests as well as the architecture checks:

- **Masked-residue recovery.** Residues are hidden in real proteins from the
  dataset and the model must name them. Random weights score about 5% (1 in 20);
  correctly loaded ESM-2 scores far above that.
- **Embedding sanity.** A protein must land closer to a lightly mutated copy of
  itself than to an unrelated protein.

The notebook stops if any check fails, before the hour is spent.

## Why mean *and* max are both cached

Keeping both doubles the file (93 MB instead of 46 MB — nothing for Drive) and
means a later experiment can try either without running the hour again. With the
cache in place, no choice made today is permanent: a different measure, a
different pooling, even a trained classifier later, all start from this same
file.
