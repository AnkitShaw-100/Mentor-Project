# Model 1 — ProtBert PPI Classifier: Documentation

Covers the **Model 1** pipeline (`ProtBert_PPI_Colab.ipynb`, mirrored as
`protbert_ppi_colab.py`) and the AUROC/AUPRC curve work added to it.

"Model 1" = the ProtBert notebook. The second notebook (`PPI_v2_Improved_Colab.ipynb`) calls
it **v1** throughout and benchmarks against it.

For dataset facts, see the companion file **`MODEL1_DATASET.md`**.

---

## Part I — What the model is

### 1. Architecture

Three stages, only the last of which is trained:

```
Protein sequence (≤1024 residues)
        │
        ▼
  ProtBert encoder            Rostlab/prot_bert, 420M params — FROZEN
  mean-pool over residues     ([CLS]/[SEP]/padding masked out)
        │
        ▼
  1024-d protein embedding    cached once per unique protein
        │
        ├──── e1 ────┐
        └──── e2 ────┤
                     ▼
  Symmetric pair features:  [ e1 * e2 , |e1 - e2| ]  →  2048-d
                     │
                     ▼
  MLP head (TRAINED)   2048 → 512 → 128 → 1
                       ReLU + BatchNorm + Dropout(0.3) between layers
                     │
                     ▼
              sigmoid → P(interaction)
```

### 2. Design decisions and why

| Decision | Rationale |
|---|---|
| **Freeze ProtBert** | Feature extraction, not fine-tuning. Fine-tuning 420M params needs an A100; freezing runs on a free T4. Cost: the encoder never adapts to the PPI task. |
| **Embed unique proteins, not pair-slots** | 18,179 unique proteins vs 100,000 pair-slots — a **5.5× compute saving**. Valid because the dataset's ID→sequence map is verified 1:1. |
| **Mean pooling, not `[CLS]`** | ProtBert has no sentence-level pretraining objective, so its `[CLS]` vector is not a meaningful sequence summary. Using it is a common and costly mistake. |
| **Mask `[CLS]`/`[SEP]`/padding before pooling** | Averaging over padding dilutes short sequences toward zero, making the embedding length-dependent. |
| **Symmetric pair features `[e1*e2, \|e1-e2\|]`** | Interaction is symmetric: (A,B) ≡ (B,A). Plain concatenation `[e1,e2]` is order-dependent and burns model capacity relearning that symmetry. Product captures agreement, absolute difference captures dissimilarity — both invariant under swap. |
| **`MAX_LEN = 1024`** | Keeps 88.17% of proteins whole (512 would keep only 60.08%). See `MODEL1_DATASET.md` §4. |
| **Length-sorted batching, `TOKEN_BUDGET=8192`** | Batches pad to similar lengths — roughly halves embedding runtime versus random order. |
| **Standardise with TRAIN statistics only** | `mu`/`sd` computed over all data would leak test distribution into training. |
| **Early-stop on validation AUPRC, not loss or accuracy** | AUPRC is the ranking metric that matters for prioritising candidates for wet-lab follow-up. |
| **Checkpoint embeddings every 100 batches** | Colab drops sessions. `embed_all` resumes from `protbert_emb_1024.npz` instead of restarting a 20–40 min pass. |

### 3. Training configuration

| Hyperparameter | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Loss | `BCEWithLogitsLoss` |
| Batch size | 256 |
| Max epochs | 40 |
| Early stopping | patience 6, monitored on validation AUPRC |
| Dropout | 0.3 |
| Seeds | `torch.manual_seed(42)`, `np.random.default_rng(42)`, `random_state=42` |

The v2 notebook observes that v1 early-stopped around epoch 7, which it reads as
**undertrained rather than converged** — a known avenue for improvement.

### 4. Notebook cell map

| Cell | Purpose |
|---|---|
| 1 | GPU check — hard stop if no CUDA (CPU run is ~15 h vs ~30 min on a T4) |
| 2 | Install `transformers`, `sentencepiece` |
| 3 | Data upload; `USE_DRIVE` toggle sets `WORK_DIR` |
| 4 | Load and profile the dataset |
| 5 | Load ProtBert, freeze, eval mode |
| 6 | **Embed all 18,179 unique proteins** (the expensive cell, checkpointed) |
| 7 | Build symmetric 2048-d pair features |
| 8 | **C1/C2/C3 protein-disjoint splits** |
| 9 | Train the MLP head |
| 10 | Evaluate across all three splits |
| 11 | Baselines — length-only, degree/frequency, ProtBert+logistic regression |
| 12 | 2×2 panel: ROC, PR, calibration, score distribution |
| **12b** | **Dedicated AUROC and AUPRC curves — added; see Part II** |
| 13 | Save model, results, baselines to `WORK_DIR` |

### 5. Evaluation protocol

The core methodological choice: **splits are protein-disjoint, not pair-random**. 25% of
proteins (4,544) are held out, then pairs are bucketed by how many of their two proteins fall
in that held-out set.

| Split | n | Meaning |
|---|---|---|
| C1 | 2,821 | both proteins seen in training — the optimistic number |
| C2 | 18,667 | one protein unseen |
| C3 | 3,132 | both proteins unseen — genuine generalisation |

Reported per split: AUROC, AUPRC, Accuracy, Precision, Recall, F1, MCC, plus a confusion
matrix on C3.

### 6. Results (v1 run, as recorded in the v2 notebook)

| Split | AUROC | AUPRC | Acc | Prec | Recall | F1 | MCC |
|---|---|---|---|---|---|---|---|
| C1 (both seen) | 0.7940 | 0.7948 | 0.7221 | 0.7189 | 0.7311 | 0.7249 | 0.4442 |
| C2 (one unseen) | 0.7639 | 0.7564 | 0.6933 | 0.6998 | 0.6743 | 0.6868 | 0.3868 |
| C3 (both unseen) | 0.7494 | 0.7490 | 0.6826 | 0.6935 | 0.6509 | 0.6715 | 0.3658 |

Against the trivial baselines (these I measured directly from the dataset):

| Model | C1 AUROC | C2 AUROC | C3 AUROC |
|---|---|---|---|
| Length-only | 0.5233 | 0.5447 | 0.5570 |
| **Degree / frequency** | **0.8230** | 0.6430 | **0.5000** |
| ProtBert + MLP | 0.7940 | 0.7639 | 0.7494 |

**The headline finding: on C1 the degree baseline (0.8230) beats ProtBert (0.7940).** A model
that reads no amino acids at all — only how often each protein appeared in training —
outperforms a 420M-parameter protein language model on a random-style split. On C3 that same
baseline drops to exactly 0.5000, dead chance, because unseen proteins carry no training
degree.

The correct reading: **C1 is contaminated, C3 is the honest number.** ProtBert's ~0.75 AUROC
on C3 is earned from sequence; its 0.79 on C1 is mostly the graph shortcut that the degree
baseline exposes. Report C3.

---

## Part II — Work performed

### 7. Added: Cell 12b — dedicated AUROC and AUPRC curves

**Files changed**
- `ProtBert_PPI_Colab.ipynb` — two new cells (markdown + code) inserted before Cell 13
- `protbert_ppi_colab.py` — the same block at line ~525 (jupytext mirror)

Placed after Cell 11 so `predict`, `Df`, `idx_tr` and the split indices are all in scope, and
before Cell 13 so the saved figures land in `WORK_DIR` alongside everything else.

**Why it was added.** Cell 12 already drew ROC and PR, but inside a 2×2 grid shared with
calibration and a score histogram — each curve rendered at roughly a quarter of the page and
saved only as part of a composite PNG. Cell 12b produces them full size and as standalone
files that can go into a slide or write-up on their own.

**Outputs**

| File | Contents |
|---|---|
| `protbert_roc_pr_curves.png` | ROC and PR side by side, 14×6 in, 200 dpi |
| `protbert_auroc_curve.png` | ROC alone, square, 200 dpi |
| `protbert_auprc_curve.png` | PR alone, square, 200 dpi |
| `curve_summary.csv` | Per split: n, positive rate, AUROC, AUPRC, AUPRC-over-chance, degree-baseline AUROC/AUPRC |

**Two deliberate departures from just replotting Cell 12:**

1. **The PR chance line is drawn per split at that split's own positive rate**, not a fixed
   0.5. C1/C2/C3 sit at 0.5009 / 0.4987 / 0.4984 — close, but a single hardcoded 0.5 line
   would misstate how far each curve clears chance. AUPRC is only interpretable against
   prevalence, so `curve_summary.csv` also reports `AUPRC_over_chance = AUPRC / positive_rate`
   to make the comparison numeric rather than visual.

2. **The degree/frequency baseline is overlaid as dashed lines in matching colours.** Given
   the leakage structure documented in `MODEL1_DATASET.md` §5, this turns the figure into a
   diagnostic instead of a scoreboard: if the dashed C1 curve tracks or exceeds the solid
   one — which, at 0.8230 vs 0.7940, it does — the viewer sees the contamination directly in
   the plot. On C3 the dashed line should sit on the diagonal. The baseline is **refit inside
   Cell 12b** so the cell runs standalone even if Cell 11 was skipped.

**Verification.** The cell was extracted from the notebook and executed against synthetic
labels and scores with a matplotlib `Agg` backend. It ran clean and wrote all four output
files; the summary table populated correctly across all three splits. This confirms the code
executes — it does **not** validate the model's real numbers, which require running the
notebook on a GPU.

### 8. Diagnosed: `NameError: name 'idx_c1' is not defined`

**Not a code defect — kernel state.**

`idx_c1` is created in Cell 8 (`protbert_ppi_colab.py:322`). The traceback showed a fresh
kernel (`/tmp/ipykernel_812`) running Cell 12 directly, so nothing upstream had been defined.
The empty axes rendered below the error were simply the `plt.subplots` call on the preceding
line, which succeeded before the failure.

**Resolution:** run the notebook top to bottom, or at minimum Cells 3 → 12 in order. Cell 12
sits at the end of a dependency chain:

| Needs | Defined in |
|---|---|
| `df`, `y` | Cell 4 / Cell 7 |
| `X`, `mu`, `sd` | Cell 7 / Cell 9 |
| `idx_tr`, `idx_val`, `idx_c1`, `idx_c2`, `idx_c3` | **Cell 8** |
| `clf`, `predict` | Cell 9 / Cell 10 |
| `Df` (degree features) | Cell 11 |

**The re-run is cheaper than it looks.** Cell 6 checkpoints to `protbert_emb_1024.npz` every
100 batches and `embed_all` resumes from it, so if that file is still in `WORK_DIR` the 20–40
min embedding pass is skipped entirely and everything else takes a couple of minutes.

Check before re-running: `print(WORK_DIR, os.listdir(WORK_DIR))` after Cell 3.

Two things wipe the cache:
- `USE_DRIVE = False` in Cell 3 — `WORK_DIR` is then Colab-local and does not survive a
  runtime restart. Set `USE_DRIVE = True` to persist it.
- A runtime disconnect or factory reset.

---

## Part III — Operating notes

### 9. Running the notebook

1. Runtime → Change runtime type → **T4 GPU** → Save. Cell 1 hard-stops without CUDA.
2. Set `USE_DRIVE = True` in Cell 3 to keep the embedding cache across sessions.
3. Run all. First run: 20–40 min in Cell 6, a few minutes for the rest. Subsequent runs with
   a warm cache: a few minutes total.

### 10. Known issues and constraints

- **`protbert_ppi_colab.py` is not importable.** It is the jupytext mirror and contains a
  Jupyter magic (`!pip install`, line 48) that is invalid Python. Run the notebook; treat the
  `.py` as a readable diff-friendly copy.
- **No GPU on this machine.** All heavy work belongs in Colab; local Python is `py -3.12`.
- **C3 has only 3,132 pairs.** It is the split that matters most and has the least statistical
  power — AUROC differences around 0.01 on C3 are within noise. Do not over-read small gains.
- **Truncation at 1,024 residues affects 11.8% of proteins**, biasing those embeddings toward
  N-terminal regions.
- **The dataset caps what any model can achieve** — randomly sampled negatives mean some
  "negatives" are unreported true interactions. See `MODEL1_DATASET.md` §8.

### 11. Where improvement is likely to come from

Ordered by expected return, informed by the diagnostics above:

1. **Train the head longer / better.** v1 early-stopped near epoch 7 — likely undertrained,
   not converged. Cheapest possible fix.
2. **Tune the decision threshold.** v1 classifies at a fixed 0.5. Accuracy, F1 and MCC in the
   results table are all threshold-dependent and all understate the model. AUROC/AUPRC are
   unaffected.
3. **Richer pair features.** v2 adds `e1 + e2` to `[e1*e2, |e1-e2|]` to capture additive
   effects the other two miss.
4. **Switch encoder to ESM-2**, which generally outperforms ProtBert on downstream tasks.
5. **Fine-tune the top few ProtBert layers** instead of freezing — needs an A100 or patience.
6. **Fix the benchmark itself.** Given the degree baseline result, better negatives would
   improve the *validity* of every number more than any modelling change improves the numbers.

---

*Companion document: `MODEL1_DATASET.md` — full dataset profile, leakage analysis, split
definitions.*
