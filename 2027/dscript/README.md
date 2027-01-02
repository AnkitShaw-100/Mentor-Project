# D-SCRIPT on this dataset

D-SCRIPT is a **trained** sequence-based interaction predictor from the Berger lab at MIT
([repo](https://github.com/samsledje/D-SCRIPT), MIT licence). It embeds each protein with
the Bepler & Berger language model, predicts a residue-residue contact map for the pair,
and pools that into one probability.

It is here as a yardstick. The notebooks in `2027/esm/` train nothing and reach 0.609 on
C3; this measures what a model that *was* trained on interactions reaches on the very same
pairs.

| Notebook | What it does | GPU |
|---|---|---|
| `01_run_dscript.ipynb` | Installs `dscript`, checks the pretrained weights behave, scores the shared subset in chunks, saves to Drive | yes |
| `02_results.ipynb` | Metrics per split, confusion matrix, ROC and separation plots | no |

## How to run

1. Open `01_run_dscript.ipynb` in Colab, set *Runtime → Change runtime type → T4 GPU →
   Save*, wait for the reconnect, then **Run all**.
2. Open `02_results.ipynb` and **Run all**.

Nothing to upload. Both notebooks download the dataset and
`../comparison/comparison_subset.tsv` straight from this repository.

Step 6 writes to Drive after each chunk, so a disconnect costs one chunk — re-run the cell
and it continues.

## Why only 8,628 pairs

D-SCRIPT stores a **full per-residue embedding** for every protein: about 6,165 numbers per
residue, in float32, with no truncation. For all 18,179 proteins in the dataset that file
works out at 145–260 GB, against roughly 107 GB of disk on a free Colab runtime. D-SCRIPT's
own code estimates about 8 MB per protein and ships `--blocks` precisely because these
files are unwieldy.

So the comparison runs on a fixed subset — every C3 pair plus an equal random sample of C1
and C2 — defined once in `../comparison/comparison_subset.tsv` and shared by all three
models. Even that subset is 139 GB if embedded in one go, which is why Step 6 embeds a
chunk, predicts, and deletes the `.h5` before moving on.

## The caveat that matters

The pretrained weights were trained on **human** protein interactions, and this dataset is
human. Some of these proteins, possibly some of these exact pairs, were in its training
set. Step 7 downloads D-SCRIPT's published human training pairs and reports the overlap
rather than leaving it to guesswork.

That does not make a strong result wrong. It makes it a different claim: not "this model
generalises to new proteins" but "this model does well on proteins it may already know".
The C1-minus-C3 gap in `02_results.ipynb` is the other half of the same question, and the
comparison notebook prints both beside the scores.

## Settings

| Setting | Value | Why |
|---|---|---|
| model | `samsl/topsy_turvy_human_v1` | the repository's recommended default |
| `MAX_LEN` | 3,000 | cuts 0.9% of the subset; exists so one 34,350-residue protein cannot exhaust GPU memory |
| `CHUNK_PAIRS` | 500 | about 13 GB of embeddings per chunk |
| threshold | 0.5 | D-SCRIPT emits a probability, so this is its own natural cut, not one tuned here |

## Not yet verified

These notebooks have been checked for syntax, and `02_results.ipynb` has been run
end-to-end against synthetic score files. The parts that need a GPU — the install, the
weight download, the probe in Step 5 and the real embedding loop — have **not** been run.
Step 5 is designed to fail loudly before the long step if the model misbehaves.
