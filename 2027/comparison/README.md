# Comparison — and the dataset itself

Two separate things live here: charts describing `merged_interactions.tsv`, which need no
model at all, and the notebook that puts all three models on one table.

## The dataset charts

Already generated, in `figures/`. Rebuild with:

```
python make_dataset_charts.py ../../merged_interactions.tsv figures
```

| File | What it shows |
|---|---|
| `dataset_balance_splits.png` | 25,000 / 25,000 label balance, and the C1/C2/C3 split sizes |
| `dataset_lengths.png` | Protein length distribution, with each model's truncation cut-off marked |
| `dataset_degree.png` | How often each protein is reused, and how pure its labels are |
| `dataset_stats.json` | Every number in those figures, for quoting |

Two of those numbers matter more than the rest.

**39.3% of proteins appear only in negative pairs.** That is the leakage the degree
baseline exploits: a model can score well on C1 by learning which proteins are *popular*,
without learning anything about binding. It is also why C3 is the headline split
everywhere in this project.

**11.9% of proteins are longer than 1,022 residues**, so ESM-2 embeds only part of them.
Each model truncates at a different point, and the chart marks all three.

## The shared subset

`comparison_subset.tsv` — 8,628 pairs: every C3 pair (2,876), plus an equal random sample
of C1 and C2. Equal sizes mean the C1-versus-C3 gap can be read straight off the table
without adjusting for different *n*.

It carries only protein ids, label and split. Sequences are not duplicated into it; every
notebook downloads `merged_interactions.tsv` and joins on the id.

**Why a subset.** D-SCRIPT and TUnA both store per-residue embeddings rather than one
vector per protein. For all 18,179 proteins that is 145–260 GB for D-SCRIPT and 23 GB for
TUnA, against roughly 107 GB of disk and 12 GB of RAM on free Colab. The ESM-2 notebooks
score all 50,000 pairs because their cache is one vector per protein — 93 MB.

## The comparison notebook

`02_compare.ipynb` — no GPU. Reads whatever score files exist and skips the rest, so it is
useful before every run has finished.

Run the others first:

1. `../esm/01_build_cache.ipynb` → the embedding cache
2. `../dscript/01_run_dscript.ipynb` then its `02_results.ipynb`
3. `../tuna/01_run_tuna.ipynb` then its `02_results.ipynb`

It rebuilds ESM-2's per-pair scores from the cache, since the ESM notebook saves summaries
rather than a score per pair. Two ESM-2 rows appear:

- **cosine (mean)** — the neutral default, fixed before seeing any result.
- **best of 12 on C3** — chosen after seeing the result, so it flatters ESM-2. Labelled as
  such, and reported because it is the fairest ceiling for the zero-training approach.

## How to read the output

The **C1 − C3 gap** column is the one to look at first.

A model that has genuinely learned something about binding should score about the same
whether or not it recognises the proteins. A model that has learned which proteins are
popular scores far better on C1 than on C3. The zero-training rows have nothing to
memorise, so their gap should sit near zero — which doubles as a check that the splits are
built correctly.

And the standing caveat: **D-SCRIPT and TUnA were trained on human PPI, and this dataset is
human.** Step 5 of the notebook prints what each one had already seen — measured for
D-SCRIPT, unmeasurable for TUnA. A trained model beating 0.609 on C3 is only interesting
once that overlap is on the table beside it.
