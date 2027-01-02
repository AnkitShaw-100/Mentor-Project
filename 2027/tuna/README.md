# TUnA on this dataset

TUnA is a **trained** transformer for sequence-based interaction prediction (Ko, Parkinson,
Liu & Wang, *Briefings in Bioinformatics* 2024). It embeds each protein with ESM-2 150M,
runs intra- and inter-protein transformer encoders, and finishes with a spectral-normalised
Gaussian process layer — which is what lets it return an **uncertainty** beside every
probability.

That second number is the reason TUnA is in this project. Nothing else here produces one.

| Notebook | What it does | GPU |
|---|---|---|
| `01_run_tuna.ipynb` | Installs TUnA-R, checks the pretrained weights behave, scores the shared subset in chunks, saves to Drive | yes |
| `02_results.ipynb` | Metrics per split, confusion matrix, and whether the uncertainty earns its keep | no |

## How to run

1. Open `01_run_tuna.ipynb` in Colab, set *Runtime → Change runtime type → T4 GPU → Save*,
   wait for the reconnect, then **Run all**.
2. Open `02_results.ipynb` and **Run all**.

Nothing to upload — both notebooks fetch what they need from this repository.

## Which repository, and why

There are two.

[`Wang-lab-UCSD/TUnA`](https://github.com/Wang-lab-UCSD/TUnA) is the manuscript code. Its
`inference.py` expects the authors' own Bernett directory layout, hardcoded relative paths,
and a single `protein_dictionary.pt` holding per-residue embeddings for every protein,
loaded whole with `torch.load`. For this dataset that dictionary is about 23 GB against
Colab's ~12 GB of RAM, and running it on custom pairs would mean rewriting their data
pipeline.

[`young-su-ko/TUnA-R`](https://github.com/young-su-ko/TUnA-R) is the authors' rewrite, MIT
licensed, and exposes `predict_pairs(pairs)` taking sequence pairs directly. Same model,
workable interface. These notebooks use it.

Two rough edges are handled in the notebook:

- **Python version.** TUnA-R's `pyproject.toml` asks for Python 3.13 and Colab is older, so
  `pip install .` is refused over a bound the code does not actually need. Step 2 installs
  the dependencies and puts `src` on `sys.path` instead.
- **Memory.** `predict_pairs` embeds every unique sequence it is handed and keeps all of
  them in a dictionary in RAM — TUnA-R's own README warns about this. All 9,386 proteins at
  once is about 12 GB, so Step 6 works in chunks with a fresh `EmbeddingStore` each time.

Only the `"tuna"` checkpoint is used. TUnA-R's own source warns that its other published
checkpoints are known to be wrong on Hugging Face.

## The caveat that matters

The released weights were trained on the **Bernett human gold-standard** set, and this
dataset is human. Some of these proteins were very likely in it. Unlike D-SCRIPT, those
training pairs are not published in a form this notebook can fetch, so the overlap is
**unmeasured** — which means any lead TUnA shows has to be read as an upper bound on its
real ability, not a clean measurement of it.

The C1-minus-C3 gap in `02_results.ipynb` is the evidence that is available: a model
relying on familiar proteins scores far better on C1 than on C3.

## Settings

| Setting | Value | Why |
|---|---|---|
| checkpoint | `tuna` | the only one TUnA-R vouches for |
| encoder | `esm2_t30_150M_UR50D`, layer 30 | TUnA's own choice — note this is the 150M model, not the 650M one `2027/esm/` uses |
| `MAX_LEN` | 1,500 | matches TUnA's own preprocessing filter; cuts 5.3% of the subset. Without a cap, a 34,350-residue protein goes through attention, which grows with the square of length |
| `CHUNK_PAIRS` | 400 | keeps one chunk's embeddings well inside RAM |
| threshold | 0.5 | TUnA emits a probability, so this is its own natural cut |

## Not yet verified

Checked for syntax, and `02_results.ipynb` has been run end-to-end against synthetic score
files. Everything needing a GPU — the install, the weight download, the probe in Step 5,
and the real scoring loop — has **not** been run. Step 5 fails loudly before the long step
if the model misbehaves, and it checks the uncertainty against its own definition,
`(1 - p) * p / 0.25`, rather than trusting it.

The install in Step 2 is the single most likely thing to break, since it works around the
package's own version bound.
