# %% [markdown]
# # ESM-2 on Protein-Protein Interaction Prediction
#
# **Dataset:** `merged_interactions.tsv` — 50,000 protein pairs, 25k interacting / 25k
# non-interacting, spanning 18,179 unique proteins.
#
# **Approach:** ESM-2 (`esm2_t33_650M_UR50D`, Meta AI, 650M params) is used as a *frozen*
# encoder through the `fair-esm` library. Each unique protein is embedded once into a
# 1280-d mean-pooled vector, then a classifier head is trained on symmetric pair features.
#
# **Outputs:** AUROC, AUPRC, Accuracy, Precision, Recall, F1 and MCC on three test splits
# (C1 / C2 / C3), a baseline comparison, and plots.
#
# **Runtime:** Set Runtime -> Change runtime type -> **T4 GPU** before running.
# Expect ~30-60 min for the embedding cell (Cell 6), everything else is fast.

# %% [markdown]
# ## Cell 1 — Confirm GPU
#
# If this says **NO GPU**, stop here and fix it before going further:
# *Runtime -> Change runtime type -> T4 GPU -> Save* (this restarts the runtime), then
# re-run this cell. ESM-2 650M on a Colab CPU would take the better part of a day.

# %%
import shutil
import subprocess

import torch

if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
else:
    print("nvidia-smi not found — no GPU driver on this runtime")

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"GPU READY: {torch.cuda.get_device_name(0)} "
          f"| {free/1e9:.1f} / {total/1e9:.1f} GB free | torch {torch.__version__}")
else:
    print("\n" + "=" * 70)
    print("NO GPU — do not continue.")
    print("Runtime -> Change runtime type -> T4 GPU -> Save, then re-run this cell.")
    print("=" * 70)

# %% [markdown]
# ## Cell 2 — Install dependencies
# Colab ships torch, numpy, pandas, scikit-learn and matplotlib already; we only need
# `fair-esm`, Meta's official ESM package.

# %%
!pip install -q fair-esm

# %%
import os
import time
import json
import numpy as np
import pandas as pd
import torch

print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## Cell 3 — Upload the data
#
# Pick the data source from the **dropdown** on the right of the cell, then run it:
#
# - **Upload from my computer** — a **Choose Files** button appears; click it, or drag
#   `merged_interactions.tsv` onto it (~62 MB, give it a minute). Re-running the cell won't
#   re-upload: if the file is already in the session it's reused.
# - **Google Drive** — Colab asks for permission to your Drive, then searches the whole
#   Drive for `merged_interactions.tsv`. Any folder works; no path to type.
#
# > **Which to choose:** uploads live in `/content`, which Colab erases when the session
# > disconnects — including the embedding checkpoints from Cell 6. If your connection is
# > flaky, or you want to come back tomorrow without re-embedding, choose **Google Drive**:
# > checkpoints and results are then saved to `MyDrive/esm2_ppi` and survive disconnects.

# %%
# @title Choose where the dataset comes from
DATA_SOURCE = "Upload from my computer"  # @param ["Upload from my computer", "Google Drive"]

FILENAME = "merged_interactions.tsv"
USE_DRIVE = DATA_SOURCE == "Google Drive"

if USE_DRIVE:
    import glob
    from google.colab import drive

    drive.mount("/content/drive")
    WORK_DIR = "/content/drive/MyDrive/esm2_ppi"

    print(f"searching your Drive for {FILENAME} ...")
    hits = sorted(glob.glob(f"/content/drive/MyDrive/**/{FILENAME}", recursive=True), key=len)
    assert hits, (f"{FILENAME} was not found anywhere in your Google Drive.\n"
                  "Upload it to Drive first, or choose 'Upload from my computer' in the dropdown.")
    DATA_PATH = hits[0]  # shortest path = closest to the Drive root
    if len(hits) > 1:
        print(f"found {len(hits)} copies, using the one nearest the root")
else:
    WORK_DIR = "/content/esm2_ppi"
    DATA_PATH = f"/content/{FILENAME}"

    if os.path.exists(DATA_PATH):
        print(f"already uploaded, reusing ({os.path.getsize(DATA_PATH)/1e6:.0f} MB)")
    else:
        from google.colab import files

        print(f"Click 'Choose Files' below and pick {FILENAME} (you can also drag it in)...")
        up = files.upload()
        assert up, "nothing was uploaded — re-run this cell"
        name = list(up.keys())[0]
        if name != FILENAME:  # accept a renamed copy
            os.rename(name, FILENAME)
            print(f"note: uploaded as '{name}', using it as {FILENAME}")

os.makedirs(WORK_DIR, exist_ok=True)
assert os.path.exists(DATA_PATH), (
    f"Not found: {DATA_PATH}\n"
    + ("Put merged_interactions.tsv in your Google Drive." if USE_DRIVE
       else "Re-run this cell and select the file.")
)
print(f"source   : {DATA_SOURCE}")
print(f"\ndata     : {DATA_PATH} ({os.path.getsize(DATA_PATH)/1e6:.0f} MB)")
print(f"work dir : {WORK_DIR}")

# %% [markdown]
# ## Cell 4 — Load and profile the dataset
# Sanity checks before touching the model: class balance, length distribution, duplicate
# pairs, and the degree distribution (which matters a great deal for how we split later).

# %%
df = pd.read_csv(DATA_PATH, sep="\t")
print("shape:", df.shape)
print(df["Label"].value_counts().to_string(), "\n")

prot = pd.concat([
    df[["Protein1", "Sequence1"]].rename(columns={"Protein1": "id", "Sequence1": "seq"}),
    df[["Protein2", "Sequence2"]].rename(columns={"Protein2": "id", "Sequence2": "seq"}),
])
proteins = prot.drop_duplicates("id").reset_index(drop=True)
lengths = proteins["seq"].str.len()

print(f"unique proteins : {len(proteins):,}")
print(f"length median   : {lengths.median():.0f}   mean: {lengths.mean():.0f}   max: {lengths.max():,}")
for c in (256, 512, 1022):
    print(f"  fraction longer than {c:>4} aa : {(lengths > c).mean():.1%}")

# One protein can appear in many pairs. Hubs are the reason a random split leaks.
degree = pd.concat([df.Protein1, df.Protein2]).value_counts()
print(f"\ndegree: median {degree.median():.0f}, max {degree.max()} ({degree.index[0]})")
print("duplicate pairs:", df.duplicated(['Protein1', 'Protein2']).sum(),
      "| self-pairs:", (df.Protein1 == df.Protein2).sum())

# %% [markdown]
# ### A caveat worth seeing up front
# Below we count how many proteins appear *only* in positive pairs, *only* in negative
# pairs, or in both. A large "negative-only" group is the signature of negatives that were
# randomly sampled rather than experimentally verified. If so, a model can score well by
# learning "which proteins are in the positive list" instead of learning interaction
# biology. We test for exactly this with a frequency baseline in Cell 11.

# %%
pos_p = set(pd.concat([df[df.Label == 1].Protein1, df[df.Label == 1].Protein2]))
neg_p = set(pd.concat([df[df.Label == 0].Protein1, df[df.Label == 0].Protein2]))
print(f"positive-only proteins : {len(pos_p - neg_p):,}")
print(f"negative-only proteins : {len(neg_p - pos_p):,}")
print(f"both                   : {len(pos_p & neg_p):,}")

# %% [markdown]
# ## Cell 5 — Load ESM-2
#
# `fair-esm` returns two things:
# - `model` — the transformer itself. We put it in eval mode and disable gradients: this is
#   feature extraction, not fine-tuning.
# - `alphabet` — ESM's vocabulary. `alphabet.get_batch_converter()` turns
#   `(name, sequence)` tuples into a padded token tensor, adding a start token `<cls>` at
#   the front and an end token `<eos>` at the back of every sequence.
#
# The weights (~2.5 GB) download on first run. To try a smaller/faster model, change
# `MODEL_NAME` to `esm2_t30_150M_UR50D` (640-d) or `esm2_t12_35M_UR50D` (480-d) — nothing
# else needs to change, since the layer count and embedding size are read from the model.

# %%
import esm

MODEL_NAME = "esm2_t33_650M_UR50D"
device = "cuda" if torch.cuda.is_available() else "cpu"

model, alphabet = getattr(esm.pretrained, MODEL_NAME)()
model = model.to(device).eval()
for p in model.parameters():
    p.requires_grad = False

batch_converter = alphabet.get_batch_converter()
REPR_LAYER = model.num_layers   # last layer: 33 for the 650M model

print(f"loaded {MODEL_NAME}: {sum(p.numel() for p in model.parameters())/1e6:.0f}M params "
      f"| {REPR_LAYER} layers | dim {model.embed_dim} | on {device}")

# Quick smoke test on one short protein — the same check as running it by hand.
_, _, toks = batch_converter([("test", "MKTIIALSYIFCLVFADYKDDDDK")])
with torch.no_grad():
    rep = model(toks.to(device), repr_layers=[REPR_LAYER])["representations"][REPR_LAYER]
print("smoke test shape:", tuple(rep.shape), "-> (1 protein, 24 residues + <cls> + <eos>, dim)")

# %% [markdown]
# ## Cell 6 — Embed every unique protein
#
# ESM-2 gives one 1280-d vector **per residue**. We need one vector **per protein**, so:
#
# - **Truncate to 1,022 residues.** ESM-2 was trained on at most 1,024 tokens, and two of
#   those are `<cls>` and `<eos>`. This keeps ~88% of proteins whole; the rest lose their
#   C-terminal tail.
# - **Mean pooling over residues only.** `<cls>`, `<eos>` and padding are masked out before
#   averaging, so a short protein in a batch of long ones isn't diluted by padding.
# - **No input rewriting.** Unlike ProtBert, ESM-2 takes the plain sequence (`"MKTA..."`,
#   no spaces) and its vocabulary already includes the rare residues `U`, `X`, `B`, `Z`, `O`.
# - **Length-sorted batching.** Sequences are sorted by length so each batch pads to a
#   similar length. Longest first, so an out-of-memory error surfaces in the first minute
#   rather than 90% of the way in.
# - **Checkpointing.** Progress is saved every 100 batches, so a dropped Colab session
#   resumes instead of restarting. Just re-run Cells 1-6. (This only survives a disconnect
#   if Cell 3 was set to **Google Drive** — uploads and `/content` are wiped.)
#
# If you hit `CUDA out of memory`, lower `TOKEN_BUDGET` to 4096 and re-run this cell.

# %%
MAX_LEN = 1022       # residues kept per protein; + <cls> + <eos> = 1,024 tokens
TOKEN_BUDGET = 8192  # tokens per batch; lower this to ~4096 if you hit CUDA OOM

EMB_PATH = os.path.join(WORK_DIR, f"{MODEL_NAME}_emb_{MAX_LEN}.npz")


@torch.no_grad()
def embed_all(ids, seqs, resume=True):
    done = {}
    if resume and os.path.exists(EMB_PATH):
        ck = np.load(EMB_PATH, allow_pickle=True)
        done = {i: v for i, v in zip(ck["ids"], ck["emb"])}
        print(f"resuming — {len(done):,} proteins already embedded")

    todo = [(i, s[:MAX_LEN].upper()) for i, s in zip(ids, seqs) if i not in done]
    if not todo:
        print("nothing to do")
    # Sort long -> short so any OOM surfaces immediately, not 90% of the way in.
    todo.sort(key=lambda x: -len(x[1]))

    batches, cur, cur_max = [], [], 0
    for pid, s in todo:
        n = len(s) + 2
        new_max = max(cur_max, n)
        if cur and new_max * (len(cur) + 1) > TOKEN_BUDGET:
            batches.append(cur)
            cur, cur_max = [(pid, s)], n
        else:
            cur.append((pid, s))
            cur_max = new_max
    if cur:
        batches.append(cur)

    print(f"{len(todo):,} proteins to embed in {len(batches):,} batches")
    t0 = time.time()

    for bi, batch in enumerate(batches):
        bids = [b[0] for b in batch]
        _, _, tokens = batch_converter(batch)
        tokens = tokens.to(device)

        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = model(tokens, repr_layers=[REPR_LAYER])["representations"][REPR_LAYER]  # (B, T, 1280)

        # Mask out padding AND the <cls>/<eos> special tokens before averaging.
        mask = ((tokens != alphabet.padding_idx)
                & (tokens != alphabet.cls_idx)
                & (tokens != alphabet.eos_idx)).unsqueeze(-1).float()
        pooled = (out.float() * mask).sum(1) / mask.sum(1).clamp(min=1)

        for pid, vec in zip(bids, pooled.cpu().numpy().astype(np.float16)):
            done[pid] = vec

        if (bi + 1) % 100 == 0 or bi == len(batches) - 1:
            el = time.time() - t0
            eta = el / (bi + 1) * (len(batches) - bi - 1)
            print(f"  batch {bi+1:,}/{len(batches):,} | {len(done):,} embedded "
                  f"| elapsed {el/60:.1f}m | eta {eta/60:.1f}m")
            np.savez_compressed(EMB_PATH,
                                ids=np.array(list(done.keys())),
                                emb=np.stack(list(done.values())))
    return done


emb_map = embed_all(proteins["id"].tolist(), proteins["seq"].tolist())
print(f"\ndone — {len(emb_map):,} embeddings, dim {next(iter(emb_map.values())).shape[0]}")

# The encoder isn't needed after this point — free the GPU for the classifier.
del model
torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 7 — Build symmetric pair features
#
# Interaction is symmetric: (A,B) and (B,A) are the same event. Naively concatenating
# `[e1, e2]` makes the model order-dependent and forces it to waste capacity learning that
# symmetry. Instead we use order-invariant combinations:
#
# - `e1 * e2`  — elementwise product, captures agreement between the two
# - `|e1 - e2|` — elementwise distance, captures dissimilarity
#
# Giving a 2560-d feature per pair (2 x 1280) that is identical under swapping the two proteins.

# %%
E = {k: v.astype(np.float32) for k, v in emb_map.items()}
DIM = next(iter(E.values())).shape[0]

e1 = np.stack([E[p] for p in df.Protein1])
e2 = np.stack([E[p] for p in df.Protein2])
X = np.concatenate([e1 * e2, np.abs(e1 - e2)], axis=1).astype(np.float32)
y = df["Label"].to_numpy().astype(np.float32)

del e1, e2
print("features:", X.shape, "| labels:", y.shape, "| positive rate:", y.mean())

# %% [markdown]
# ## Cell 8 — Splitting: why random splitting is wrong here
#
# The standard mistake in PPI benchmarking. With a random pair-level split, a hub protein
# like Q9H4M7 (109 pairs) has most of its pairs in train and a few in test. The model
# memorizes "Q9H4M7 is sticky" and scores well on test without learning anything
# generalizable.
#
# We hold out 25% of *proteins* (seed 42, so the split is reproducible) and sort every pair
# by how many of its two proteins were held out:
#
# | Split | Definition | What it measures |
# |---|---|---|
# | **C1** | both proteins seen in training | optimistic; what a random split would report |
# | **C2** | exactly one protein unseen | can it generalise to a new partner? |
# | **C3** | both proteins unseen | genuine generalisation to novel proteins — **the headline** |

# %%
from sklearn.model_selection import train_test_split

RNG = np.random.default_rng(42)
all_prot = proteins["id"].to_numpy()
held = set(RNG.choice(all_prot, size=int(0.25 * len(all_prot)), replace=False))

in1 = df.Protein1.isin(held).to_numpy()
in2 = df.Protein2.isin(held).to_numpy()
n_unseen = in1.astype(int) + in2.astype(int)

idx_c1_pool = np.where(n_unseen == 0)[0]   # both proteins seen -> train/val/C1-test
idx_c2 = np.where(n_unseen == 1)[0]
idx_c3 = np.where(n_unseen == 2)[0]

idx_tr, idx_tmp = train_test_split(idx_c1_pool, test_size=0.2, random_state=42, stratify=y[idx_c1_pool])
idx_val, idx_c1 = train_test_split(idx_tmp, test_size=0.5, random_state=42, stratify=y[idx_tmp])

for nm, ix in [("train", idx_tr), ("val", idx_val), ("C1 test", idx_c1),
               ("C2 test", idx_c2), ("C3 test", idx_c3)]:
    print(f"{nm:>8}: {len(ix):>6,} pairs | positive rate {y[ix].mean():.3f}")

# %% [markdown]
# ## Cell 9 — Train the classifier head
# A 2-layer MLP on the frozen features. Early stopping on validation AUPRC.

# %%
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score

torch.manual_seed(42)

# Standardise using TRAIN statistics only — computing them over all data leaks test info.
mu, sd = X[idx_tr].mean(0), X[idx_tr].std(0) + 1e-6


def to_tensor(ix):
    return torch.tensor((X[ix] - mu) / sd), torch.tensor(y[ix])


Xtr, ytr = to_tensor(idx_tr)
Xva, yva = to_tensor(idx_val)

clf = nn.Sequential(
    nn.Linear(2 * DIM, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.3),
    nn.Linear(512, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
    nn.Linear(128, 1),
).to(device)

opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.BCEWithLogitsLoss()
loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=256, shuffle=True)

best, best_state, patience = -1, None, 0
for epoch in range(40):
    clf.train()
    tot = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = lossf(clf(xb).squeeze(1), yb)
        loss.backward()
        opt.step()
        tot += loss.item() * len(xb)

    clf.eval()
    with torch.no_grad():
        pv = torch.sigmoid(clf(Xva.to(device)).squeeze(1)).cpu().numpy()
    ap = average_precision_score(yva.numpy(), pv)
    print(f"epoch {epoch+1:>2} | train loss {tot/len(Xtr):.4f} | val AUPRC {ap:.4f}")

    if ap > best:
        best, best_state, patience = ap, {k: v.clone() for k, v in clf.state_dict().items()}, 0
    else:
        patience += 1
        if patience >= 6:
            print(f"early stop — best val AUPRC {best:.4f}")
            break

clf.load_state_dict(best_state)

# %% [markdown]
# ## Cell 10 — Evaluate across all three splits
#
# What each score means (threshold 0.5 for the threshold-based ones):
#
# | Score | Meaning |
# |---|---|
# | **AUROC** | Probability a random interacting pair is ranked above a random non-interacting one. 0.5 = chance, 1.0 = perfect. Threshold-free. |
# | **AUPRC** | Average precision over all recall levels. Chance = the split's positive rate (~0.50 here). |
# | **Accuracy** | Fraction of pairs predicted correctly. |
# | **Precision** | Of pairs predicted "interacting", how many really are. |
# | **Recall** | Of the truly interacting pairs, how many the model found. |
# | **F1** | Harmonic mean of precision and recall. |
# | **MCC** | Correlation between prediction and truth, -1 to 1; robust summary of the confusion matrix. |

# %%
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef, confusion_matrix)


@torch.no_grad()
def predict(ix):
    clf.eval()
    xb = torch.tensor((X[ix] - mu) / sd).to(device)
    out = []
    for i in range(0, len(xb), 4096):
        out.append(torch.sigmoid(clf(xb[i:i + 4096]).squeeze(1)).cpu().numpy())
    return np.concatenate(out)


def report(name, ix, thr=0.5):
    p = predict(ix)
    t, yy = (p >= thr).astype(int), y[ix]
    return {
        "split": name, "n": len(ix),
        "AUROC": roc_auc_score(yy, p), "AUPRC": average_precision_score(yy, p),
        "Acc": accuracy_score(yy, t), "Prec": precision_score(yy, t, zero_division=0),
        "Recall": recall_score(yy, t), "F1": f1_score(yy, t), "MCC": matthews_corrcoef(yy, t),
    }


results = pd.DataFrame([report("C1 (random, both seen)", idx_c1),
                        report("C2 (one unseen)", idx_c2),
                        report("C3 (both unseen)", idx_c3)])
print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print("\nConfusion matrix, C3 (strictest) — rows true, cols predicted:")
print(confusion_matrix(y[idx_c3], (predict(idx_c3) >= 0.5).astype(int)))

c3 = results.iloc[2]
print(f"\nHEADLINE (C3, both proteins unseen): AUROC {c3.AUROC:.4f} | Recall {c3.Recall:.4f} "
      f"| Accuracy {c3.Acc:.4f} | F1 {c3.F1:.4f}")

# %% [markdown]
# ## Cell 11 — Baselines: is ESM-2 actually earning its keep?
#
# The number that matters is not ESM-2's absolute score but its margin over trivial
# baselines. Two of them:
#
# 1. **Length-only** — logistic regression on just the two sequence lengths. If this scores
#    well, the "signal" is a length artefact.
# 2. **Degree/frequency** — how often each protein appears in the *training* pairs, and its
#    training positive rate. This is the leakage detector. If it rivals ESM-2 on the C1
#    split, the benchmark is measuring topology memorisation, not biology. On C3 it should
#    collapse to chance, since unseen proteins have no training degree.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

lens = dict(zip(proteins["id"], proteins["seq"].str.len()))
L = np.stack([[lens[a], lens[b]] for a, b in zip(df.Protein1, df.Protein2)]).astype(np.float32)
Lf = np.column_stack([L.min(1), L.max(1), np.abs(L[:, 0] - L[:, 1]), L.sum(1)])

tr_deg = pd.concat([df.iloc[idx_tr].Protein1, df.iloc[idx_tr].Protein2]).value_counts()
tr_pos = pd.concat([df.iloc[idx_tr][y[idx_tr] == 1].Protein1,
                    df.iloc[idx_tr][y[idx_tr] == 1].Protein2]).value_counts()
D = np.stack([[tr_deg.get(a, 0), tr_deg.get(b, 0), tr_pos.get(a, 0), tr_pos.get(b, 0)]
              for a, b in zip(df.Protein1, df.Protein2)]).astype(np.float32)
Df = np.column_stack([D[:, :2].min(1), D[:, :2].max(1), D[:, 2:].min(1), D[:, 2:].max(1)])

rows = []
for bname, feats in [("length-only", Lf), ("degree/frequency", Df)]:
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(feats[idx_tr], y[idx_tr])
    for sname, ix in [("C1", idx_c1), ("C2", idx_c2), ("C3", idx_c3)]:
        pr = m.predict_proba(feats[ix])[:, 1]
        rows.append({"baseline": bname, "split": sname,
                     "AUROC": roc_auc_score(y[ix], pr),
                     "AUPRC": average_precision_score(y[ix], pr),
                     "Acc": accuracy_score(y[ix], (pr >= .5).astype(int))})

# Logistic regression directly on the ESM-2 features — shows how much the MLP head adds.
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
lr.fit(X[idx_tr], y[idx_tr])
for sname, ix in [("C1", idx_c1), ("C2", idx_c2), ("C3", idx_c3)]:
    pr = lr.predict_proba(X[ix])[:, 1]
    rows.append({"baseline": "ESM-2 + logistic reg", "split": sname,
                 "AUROC": roc_auc_score(y[ix], pr),
                 "AUPRC": average_precision_score(y[ix], pr),
                 "Acc": accuracy_score(y[ix], (pr >= .5).astype(int))})

for sname, ix in [("C1", idx_c1), ("C2", idx_c2), ("C3", idx_c3)]:
    r = report(sname, ix)
    rows.append({"baseline": "ESM-2 + MLP", "split": sname,
                 "AUROC": r["AUROC"], "AUPRC": r["AUPRC"], "Acc": r["Acc"]})

baselines = pd.DataFrame(rows).pivot(index="baseline", columns="split",
                                     values=["AUROC", "AUPRC", "Acc"])
print(baselines.to_string(float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# ## Cell 12 — Plots: ROC, precision-recall, calibration, score distribution

# %%
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
splits = [("C1 (both seen)", idx_c1), ("C2 (one unseen)", idx_c2), ("C3 (both unseen)", idx_c3)]

for nm, ix in splits:
    p, yy = predict(ix), y[ix]
    fpr, tpr, _ = roc_curve(yy, p)
    ax[0, 0].plot(fpr, tpr, label=f"{nm} — AUC {roc_auc_score(yy, p):.3f}")
    pre, rec, _ = precision_recall_curve(yy, p)
    ax[0, 1].plot(rec, pre, label=f"{nm} — AP {average_precision_score(yy, p):.3f}")
    fr, mp = calibration_curve(yy, p, n_bins=10)
    ax[1, 0].plot(mp, fr, "o-", label=nm)

ax[0, 0].plot([0, 1], [0, 1], "k--", lw=.8)
ax[0, 0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC — ESM-2")
ax[0, 1].axhline(.5, color="k", ls="--", lw=.8)
ax[0, 1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall — ESM-2")
ax[1, 0].plot([0, 1], [0, 1], "k--", lw=.8)
ax[1, 0].set(xlabel="Mean predicted probability", ylabel="Observed fraction positive",
             title="Calibration")

pc3 = predict(idx_c3)
ax[1, 1].hist(pc3[y[idx_c3] == 0], bins=40, alpha=.6, label="non-interacting", density=True)
ax[1, 1].hist(pc3[y[idx_c3] == 1], bins=40, alpha=.6, label="interacting", density=True)
ax[1, 1].set(xlabel="Predicted probability", ylabel="Density",
             title="Score separation on C3 (hardest split)")

for a in ax.ravel():
    a.legend(fontsize=8)
    a.grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(WORK_DIR, "esm2_ppi_performance.png"), dpi=150)
plt.show()

# %% [markdown]
# ## Cell 12b — Dedicated AUROC and AUPRC curves
#
# The same two curves as above, drawn full size and saved as separate files so they can go
# into a slide or write-up on their own. Two additions worth having:
#
# - **The PR baseline is the split's own positive rate**, not a fixed 0.5. The three splits
#   are not balanced identically, so a single dashed line at 0.5 would misstate how much
#   each curve beats chance. AUPRC is only interpretable against that prevalence.
# - **The degree/frequency baseline is overlaid as dashed lines.** On C1 it is the leakage
#   check from Cell 11 — if its curve tracks ESM-2's, that split is measuring topology
#   memorisation. On C3 it should collapse onto the diagonal.

# %%
CURVE_SPLITS = [("C1 (both seen)", idx_c1), ("C2 (one unseen)", idx_c2),
                ("C3 (both unseen)", idx_c3)]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]

# degree/frequency baseline, refit here so this cell stands alone if Cell 11 was skipped
deg_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
deg_lr.fit(Df[idx_tr], y[idx_tr])

curve_rows = []

fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6))

for (nm, ix), c in zip(CURVE_SPLITS, COLORS):
    p, yy = predict(ix), y[ix]
    auroc, auprc = roc_auc_score(yy, p), average_precision_score(yy, p)
    prevalence = yy.mean()

    fpr, tpr, _ = roc_curve(yy, p)
    ax_roc.plot(fpr, tpr, color=c, lw=2, label=f"{nm} — AUROC {auroc:.3f}")

    pre, rec, _ = precision_recall_curve(yy, p)
    ax_pr.plot(rec, pre, color=c, lw=2, label=f"{nm} — AUPRC {auprc:.3f}")
    ax_pr.axhline(prevalence, color=c, ls=":", lw=1, alpha=.7)

    # degree baseline for the same split
    pb = deg_lr.predict_proba(Df[ix])[:, 1]
    fpr_b, tpr_b, _ = roc_curve(yy, pb)
    ax_roc.plot(fpr_b, tpr_b, color=c, lw=1, ls="--", alpha=.55,
                label=f"{nm} degree baseline — {roc_auc_score(yy, pb):.3f}")
    pre_b, rec_b, _ = precision_recall_curve(yy, pb)
    ax_pr.plot(rec_b, pre_b, color=c, lw=1, ls="--", alpha=.55,
               label=f"{nm} degree baseline — {average_precision_score(yy, pb):.3f}")

    curve_rows.append({"split": nm, "n": len(ix), "positive_rate": prevalence,
                       "AUROC": auroc, "AUPRC": auprc,
                       "AUPRC_over_chance": auprc / prevalence,
                       "degree_AUROC": roc_auc_score(yy, pb),
                       "degree_AUPRC": average_precision_score(yy, pb)})

ax_roc.plot([0, 1], [0, 1], "k--", lw=.8, label="chance")
ax_roc.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
           ylabel="True positive rate", title="ROC — ESM-2 + MLP")
ax_pr.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
          title="Precision-Recall — ESM-2 + MLP\n(dotted = that split's positive rate)")

for a in (ax_roc, ax_pr):
    a.legend(fontsize=8, loc="lower left" if a is ax_roc else "lower right")
    a.grid(alpha=.3)
    a.set_aspect("equal")

plt.tight_layout()
plt.savefig(os.path.join(WORK_DIR, "esm2_roc_pr_curves.png"), dpi=200,
            bbox_inches="tight")
plt.show()

# each curve on its own, for slides that want one figure at a time
for which, ax_title, fname in [("roc", "ROC", "esm2_auroc_curve.png"),
                               ("pr", "Precision-Recall", "esm2_auprc_curve.png")]:
    f, a = plt.subplots(figsize=(6.5, 6))
    for (nm, ix), c in zip(CURVE_SPLITS, COLORS):
        p, yy = predict(ix), y[ix]
        if which == "roc":
            fpr, tpr, _ = roc_curve(yy, p)
            a.plot(fpr, tpr, color=c, lw=2, label=f"{nm} — {roc_auc_score(yy, p):.3f}")
        else:
            pre, rec, _ = precision_recall_curve(yy, p)
            a.plot(rec, pre, color=c, lw=2,
                   label=f"{nm} — {average_precision_score(yy, p):.3f}")
            a.axhline(yy.mean(), color=c, ls=":", lw=1, alpha=.7)
    if which == "roc":
        a.plot([0, 1], [0, 1], "k--", lw=.8, label="chance")
        a.set(xlabel="False positive rate", ylabel="True positive rate")
    else:
        a.set(xlabel="Recall", ylabel="Precision")
    a.set(xlim=(0, 1), ylim=(0, 1.02), title=f"{ax_title} — ESM-2 + MLP")
    a.legend(fontsize=9, loc="lower left" if which == "roc" else "lower right")
    a.grid(alpha=.3)
    a.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(WORK_DIR, fname), dpi=200, bbox_inches="tight")
    plt.show()

curve_summary = pd.DataFrame(curve_rows)
print(curve_summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
curve_summary.to_csv(os.path.join(WORK_DIR, "esm2_curve_summary.csv"), index=False)

# %% [markdown]
# ## Cell 13 — Save everything
#
# Everything lands in `WORK_DIR`. If you did **not** use Drive, download the folder before
# closing the tab — `/content` is wiped when the session ends. The last lines of this cell
# zip it and trigger a browser download.

# %%
torch.save({"state_dict": clf.state_dict(), "mu": mu, "sd": sd,
            "dim": DIM, "max_len": MAX_LEN, "encoder": MODEL_NAME},
           os.path.join(WORK_DIR, "esm2_ppi_head.pt"))
results.to_csv(os.path.join(WORK_DIR, "esm2_results_by_split.csv"), index=False)
baselines.to_csv(os.path.join(WORK_DIR, "esm2_baseline_comparison.csv"))
print("saved to", WORK_DIR)
print(os.listdir(WORK_DIR))

if not USE_DRIVE:
    shutil.make_archive("/content/esm2_ppi_results", "zip", WORK_DIR)
    from google.colab import files
    files.download("/content/esm2_ppi_results.zip")

# %% [markdown]
# ## How to read the results
#
# - **C3 is the headline.** Both proteins were never seen in training, so the degree
#   shortcut is useless there (its AUROC should sit at ~0.50). Whatever ESM-2 scores on C3 is
#   what it actually learned from sequence.
# - **C1 vs C3 gap.** A large drop is a finding, not a failure — it shows how much of the
#   C1 number comes from memorising proteins. Report both.
# - **Degree baseline on C1** (Cell 11). If ESM-2's C1 score is close to it, the C1 number
#   is mostly leakage.
# - **Recall vs Precision.** At the fixed 0.5 threshold the model may favour one class.
#   Check the confusion matrix in Cell 10 — if recall is low, the threshold can be tuned on
#   the validation set.
