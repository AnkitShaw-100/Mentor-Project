# %% [markdown]
# # PPI Prediction v2 — ESM-2, richer features, and fine-tuning
#
# Follow-up to `ProtBert_PPI_Colab.ipynb`, which scored **C3 AUROC 0.749** with frozen
# ProtBert embeddings. This notebook attacks that number two ways:
#
# **Tier 1 — better frozen representations** (~30 min)
# ESM-2 650M instead of ProtBert, mean+max pooling instead of mean alone, an extra feature
# block, a gradient-boosting model ensembled with the MLP, and a tuned decision threshold.
#
# **Tier 2 — fine-tuning** (~2-3 h)
# Stop freezing the encoder. Train its top layers *through* the pair loss so the
# representation learns what makes proteins interact, not just what makes them similar.
# This is where the largest gain lives.
#
# The splits are seeded identically to v1, so every number here is directly comparable to
# your ProtBert baseline.
#
# > **Run order:** Part A, then Part B (Tier 1). Part C (Tier 2) is independent of Part B —
# > you can run it straight after Part A if you only want the fine-tuning result.

# %% [markdown]
# # PART A — Setup

# %% [markdown]
# ## Cell A1 — Confirm GPU
# Runtime -> Change runtime type -> **T4 GPU** -> Save if this says NO GPU.

# %%
import shutil
import subprocess

import torch

if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"GPU READY: {torch.cuda.get_device_name(0)} "
          f"| {free/1e9:.1f} / {total/1e9:.1f} GB free | torch {torch.__version__}")
else:
    print("\n" + "=" * 70)
    print("NO GPU — do not continue. Runtime -> Change runtime type -> T4 GPU -> Save.")
    print("=" * 70)

# %%
!pip install -q transformers sentencepiece lightgbm

# %%
import gc
import os
import time

import numpy as np
import pandas as pd

# %% [markdown]
# ## Cell A2 — Upload the data
# Click **Choose Files** and pick `merged_interactions.tsv` (or drag it in).

# %%
USE_DRIVE = False  # True = read from / checkpoint to Drive, survives disconnects

FILENAME = "merged_interactions.tsv"

if USE_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    WORK_DIR = "/content/drive/MyDrive/protbert_ppi"
    DATA_PATH = f"/content/drive/MyDrive/{FILENAME}"
else:
    WORK_DIR = "/content/protbert_ppi"
    DATA_PATH = f"/content/{FILENAME}"
    if os.path.exists(DATA_PATH):
        print(f"already uploaded, reusing ({os.path.getsize(DATA_PATH)/1e6:.0f} MB)")
    else:
        from google.colab import files

        print(f"Click 'Choose Files' and pick {FILENAME}...")
        up = files.upload()
        assert up, "nothing uploaded — re-run this cell"
        name = list(up.keys())[0]
        if name != FILENAME:
            os.rename(name, FILENAME)

os.makedirs(WORK_DIR, exist_ok=True)
assert os.path.exists(DATA_PATH), f"Not found: {DATA_PATH}"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"data: {DATA_PATH} | work dir: {WORK_DIR} | device: {device}")

# %%
df = pd.read_csv(DATA_PATH, sep="\t")
prot = pd.concat([
    df[["Protein1", "Sequence1"]].rename(columns={"Protein1": "id", "Sequence1": "seq"}),
    df[["Protein2", "Sequence2"]].rename(columns={"Protein2": "id", "Sequence2": "seq"}),
])
proteins = prot.drop_duplicates("id").reset_index(drop=True)
y = df["Label"].to_numpy().astype(np.float32)
SEQ = dict(zip(proteins["id"], proteins["seq"]))
print(f"{len(df):,} pairs | {len(proteins):,} unique proteins | positive rate {y.mean():.3f}")

# %% [markdown]
# ## Cell A3 — Splits (identical seed to v1)
# Same protein-disjoint C1/C2/C3 construction as the ProtBert notebook, same `seed=42`, so
# results are directly comparable. C1 = both proteins seen in training, C2 = one unseen,
# C3 = both unseen (the honest generalisation number).

# %%
from sklearn.model_selection import train_test_split

RNG = np.random.default_rng(42)
held = set(RNG.choice(proteins["id"].to_numpy(),
                      size=int(0.25 * len(proteins)), replace=False))
n_unseen = df.Protein1.isin(held).to_numpy().astype(int) + df.Protein2.isin(held).to_numpy().astype(int)

idx_pool = np.where(n_unseen == 0)[0]
idx_c2 = np.where(n_unseen == 1)[0]
idx_c3 = np.where(n_unseen == 2)[0]
idx_tr, idx_tmp = train_test_split(idx_pool, test_size=0.2, random_state=42, stratify=y[idx_pool])
idx_val, idx_c1 = train_test_split(idx_tmp, test_size=0.5, random_state=42, stratify=y[idx_tmp])

SPLITS = [("C1", idx_c1), ("C2", idx_c2), ("C3", idx_c3)]
for nm, ix in [("train", idx_tr), ("val", idx_val)] + SPLITS:
    print(f"{nm:>5}: {len(ix):>6,} pairs | pos rate {y[ix].mean():.3f}")

# %% [markdown]
# ## Cell A4 — Shared evaluation helpers
# One `evaluate()` used by every model in this notebook, so nothing is compared unfairly.
#
# `tune_threshold` matters more than it looks: the v1 notebook classified at a fixed 0.5,
# which is an arbitrary cut. Picking the MCC-optimal threshold **on validation only** is
# free accuracy and F1. It cannot change AUROC/AUPRC, which are threshold-independent.

# %%
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)


def tune_threshold(yv, pv):
    grid = np.quantile(pv, np.linspace(0.05, 0.95, 181))
    return float(max(grid, key=lambda t: matthews_corrcoef(yv, (pv >= t).astype(int))))


def evaluate(name, preds, thr=0.5):
    """preds: dict split -> probability array, aligned with SPLITS index arrays."""
    rows = []
    for sname, ix in SPLITS:
        p, yy = preds[sname], y[ix]
        t = (p >= thr).astype(int)
        rows.append({"model": name, "split": sname, "n": len(ix),
                     "AUROC": roc_auc_score(yy, p), "AUPRC": average_precision_score(yy, p),
                     "Acc": accuracy_score(yy, t), "Prec": precision_score(yy, t, zero_division=0),
                     "Recall": recall_score(yy, t), "F1": f1_score(yy, t),
                     "MCC": matthews_corrcoef(yy, t)})
    return pd.DataFrame(rows)


ALL_RESULTS = []  # every model appends here; Part D prints the comparison

# %% [markdown]
# # PART B — Tier 1: better frozen representations

# %% [markdown]
# ## Cell B1 — Generic encoder + mean&max pooling
#
# Three changes from v1:
#
# 1. **ESM-2 650M.** Trained on more sequence data with a better-tuned recipe than ProtBert,
#    and consistently stronger on PPI benchmarks despite being *smaller* (650M vs 420M
#    params but far fewer layers of wasted capacity).
# 2. **Tokenizer differences are handled properly.** ProtBert needs residues
#    space-separated (`"M K T"`); ESM-2 takes the raw string (`"MKT"`). Feeding ESM-2
#    space-separated input silently destroys it — a common and near-invisible bug.
# 3. **Mean + max pooling.** Mean alone smears out the interface patches that actually
#    determine binding. Max keeps the strongest activation per dimension. Concatenating
#    gives 2x the dimensions and reliably beats either alone.

# %%
from transformers import AutoModel, AutoTokenizer

ESM_MODEL = "facebook/esm2_t33_650M_UR50D"  # swap to esm2_t30_150M_UR50D if VRAM is tight
MAX_LEN = 1024
TOKEN_BUDGET = 8192  # lower to 4096 on CUDA OOM


def prep_seq(seq, model_name, max_len=MAX_LEN):
    s = seq[:max_len].upper()
    if "prot_bert" in model_name:  # ProtBert: space-separated, rare residues -> X
        for r in "UZOB":
            s = s.replace(r, "X")
        return " ".join(s)
    return s  # ESM-2: raw sequence


@torch.no_grad()
def embed_proteins(model_name, ids, seqs, tag, max_len=MAX_LEN, budget=TOKEN_BUDGET):
    """Embed each protein to [mean ; max] over residue states. Resumable."""
    path = os.path.join(WORK_DIR, f"emb_{tag}_{max_len}.npz")
    done = {}
    if os.path.exists(path):
        ck = np.load(path, allow_pickle=True)
        done = {i: v for i, v in zip(ck["ids"], ck["emb"])}
        print(f"resuming — {len(done):,} already embedded")

    todo = [(i, s) for i, s in zip(ids, seqs) if i not in done]
    if not todo:
        print("all cached")
        return done, path

    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to(device).eval()
    for p in mdl.parameters():
        p.requires_grad = False
    print(f"{model_name}: {sum(p.numel() for p in mdl.parameters())/1e6:.0f}M params on {device}")

    todo.sort(key=lambda x: -len(x[1]))  # longest first: OOM surfaces immediately
    batches, cur, cmax = [], [], 0
    for pid, s in todo:
        n = min(len(s), max_len) + 2
        if cur and max(cmax, n) * (len(cur) + 1) > budget:
            batches.append(cur)
            cur, cmax = [(pid, s)], n
        else:
            cur.append((pid, s))
            cmax = max(cmax, n)
    if cur:
        batches.append(cur)

    print(f"{len(todo):,} proteins in {len(batches):,} batches")
    t0 = time.time()
    for bi, b in enumerate(batches):
        enc = tok([prep_seq(s, model_name, max_len) for _, s in b], return_tensors="pt",
                  padding=True, truncation=True, max_length=max_len + 2).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            h = mdl(**enc).last_hidden_state
        m = enc["attention_mask"].clone()
        m[:, 0] = 0  # drop CLS/BOS
        m[torch.arange(m.size(0)), enc["attention_mask"].sum(1) - 1] = 0  # drop SEP/EOS
        mf = m.unsqueeze(-1).float()
        h = h.float()
        mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
        mx = h.masked_fill(mf == 0, -1e4).max(1).values
        for pid, v in zip([p for p, _ in b],
                          torch.cat([mean, mx], -1).cpu().numpy().astype(np.float16)):
            done[pid] = v
        if (bi + 1) % 100 == 0 or bi == len(batches) - 1:
            el = time.time() - t0
            print(f"  {bi+1:,}/{len(batches):,} | {len(done):,} done "
                  f"| {el/60:.1f}m elapsed | eta {el/(bi+1)*(len(batches)-bi-1)/60:.1f}m")
            np.savez_compressed(path, ids=np.array(list(done.keys())),
                                emb=np.stack(list(done.values())))
    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return done, path


esm_emb, ESM_PATH = embed_proteins(ESM_MODEL, proteins["id"].tolist(),
                                   proteins["seq"].tolist(), "esm2_650m")
print(f"\ndone — {len(esm_emb):,} embeddings, dim {next(iter(esm_emb.values())).shape[0]}")

# %% [markdown]
# ## Cell B2 — Richer pair features
#
# v1 used `[e1*e2, |e1-e2|]`. Adding `e1+e2` captures additive effects the other two miss
# (a product is blind to the case where both are large-negative vs both large-positive in
# the same way a sum is not). All three are order-invariant, which is required: (A,B) and
# (B,A) are the same interaction, so the features must be identical under swapping.

# %%
def build_features(emb, dtype=np.float32):
    E = {k: v.astype(dtype) for k, v in emb.items()}
    a = np.stack([E[p] for p in df.Protein1])
    b = np.stack([E[p] for p in df.Protein2])
    X = np.concatenate([a * b, np.abs(a - b), a + b], axis=1).astype(dtype)
    del a, b, E
    gc.collect()
    return X


X = build_features(esm_emb)
print("features:", X.shape, f"({X.nbytes/1e9:.2f} GB)")

# %% [markdown]
# ## Cell B3 — MLP head, better trained than v1
# v1 early-stopped around epoch 7, which suggests it was undertrained rather than
# converged. Changes: cosine LR schedule with warmup, wider first layer, more patience.

# %%
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
DIM = X.shape[1]

mu, sd = X[idx_tr].mean(0), X[idx_tr].std(0) + 1e-6  # TRAIN stats only — no leakage


def std_t(ix):
    return torch.tensor((X[ix] - mu) / sd)


Xtr, ytr = std_t(idx_tr), torch.tensor(y[idx_tr])
Xva, yva = std_t(idx_val), torch.tensor(y[idx_val])

mlp = nn.Sequential(
    nn.Linear(DIM, 1024), nn.GELU(), nn.BatchNorm1d(1024), nn.Dropout(0.4),
    nn.Linear(1024, 256), nn.GELU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
    nn.Linear(256, 1),
).to(device)

EPOCHS = 60
opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-3)
loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=256, shuffle=True, drop_last=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=EPOCHS,
                                            steps_per_epoch=len(loader), pct_start=0.15)
lossf = nn.BCEWithLogitsLoss()

best, best_state, patience = -1, None, 0
for ep in range(EPOCHS):
    mlp.train()
    tot = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = lossf(mlp(xb).squeeze(1), yb)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item() * len(xb)
    mlp.eval()
    with torch.no_grad():
        pv = torch.sigmoid(mlp(Xva.to(device)).squeeze(1)).cpu().numpy()
    ap = average_precision_score(yva.numpy(), pv)
    if ep % 5 == 0 or ap > best:
        print(f"epoch {ep+1:>2} | loss {tot/len(Xtr):.4f} | val AUPRC {ap:.4f}")
    if ap > best:
        best, best_state, patience = ap, {k: v.clone() for k, v in mlp.state_dict().items()}, 0
    else:
        patience += 1
        if patience >= 12:
            print(f"early stop — best val AUPRC {best:.4f}")
            break
mlp.load_state_dict(best_state)


@torch.no_grad()
def mlp_predict(ix):
    mlp.eval()
    xb = std_t(ix).to(device)
    return np.concatenate([torch.sigmoid(mlp(xb[i:i+4096]).squeeze(1)).cpu().numpy()
                           for i in range(0, len(xb), 4096)])


mlp_val = mlp_predict(idx_val)
mlp_preds = {s: mlp_predict(ix) for s, ix in SPLITS}

# %% [markdown]
# ## Cell B4 — LightGBM on the same features
# Tree ensembles frequently beat MLPs on embedding-derived tabular features, and their
# errors are decorrelated enough from the MLP's that averaging the two usually helps.
# `feature_fraction=0.25` keeps it fast on 6k columns.

# %%
import lightgbm as lgb

gbm = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63,
                         feature_fraction=0.25, bagging_fraction=0.8, bagging_freq=1,
                         min_child_samples=40, verbose=-1, n_jobs=-1)
gbm.fit(X[idx_tr], y[idx_tr], eval_set=[(X[idx_val], y[idx_val])], eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])
print("best iteration:", gbm.best_iteration_)

gbm_val = gbm.predict_proba(X[idx_val])[:, 1]
gbm_preds = {s: gbm.predict_proba(X[ix])[:, 1] for s, ix in SPLITS}

# %% [markdown]
# ## Cell B5 — Ensemble and threshold tuning
# Weight chosen on validation, threshold tuned on validation. Test splits stay untouched.

# %%
ws = np.linspace(0, 1, 21)
w = float(max(ws, key=lambda w: average_precision_score(y[idx_val], w * mlp_val + (1 - w) * gbm_val)))
ens_val = w * mlp_val + (1 - w) * gbm_val
thr = tune_threshold(y[idx_val], ens_val)
print(f"ensemble weight (MLP): {w:.2f} | tuned threshold: {thr:.3f} (v1 used a fixed 0.500)")

ens_preds = {s: w * mlp_preds[s] + (1 - w) * gbm_preds[s] for s, _ in SPLITS}

ALL_RESULTS += [
    evaluate("ESM2 + MLP", mlp_preds, tune_threshold(y[idx_val], mlp_val)),
    evaluate("ESM2 + LightGBM", gbm_preds, tune_threshold(y[idx_val], gbm_val)),
    evaluate("ESM2 + ensemble (Tier 1)", ens_preds, thr),
]
print(pd.concat(ALL_RESULTS[-3:]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# ## Cell B6 — Optional: concatenate ProtBert embeddings too
# Only useful if you still have `protbert_emb_1024.npz` from the v1 notebook in `WORK_DIR`.
# Two encoders pretrained differently make partly independent errors, so concatenating
# sometimes adds a point or two. Skipped automatically if the file isn't there.

# %%
PB_PATH = os.path.join(WORK_DIR, "protbert_emb_1024.npz")
if os.path.exists(PB_PATH):
    ck = np.load(PB_PATH, allow_pickle=True)
    pb = {i: v for i, v in zip(ck["ids"], ck["emb"])}
    combo = {k: np.concatenate([esm_emb[k], pb[k]]) for k in esm_emb if k in pb}
    print(f"combined dim: {next(iter(combo.values())).shape[0]}")
    Xc = build_features(combo)
    g2 = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63,
                            feature_fraction=0.2, bagging_fraction=0.8, bagging_freq=1,
                            min_child_samples=40, verbose=-1, n_jobs=-1)
    g2.fit(Xc[idx_tr], y[idx_tr], eval_set=[(Xc[idx_val], y[idx_val])],
           eval_metric="average_precision",
           callbacks=[lgb.early_stopping(100, verbose=False)])
    v2 = g2.predict_proba(Xc[idx_val])[:, 1]
    ALL_RESULTS.append(evaluate("ESM2+ProtBert + LightGBM",
                                {s: g2.predict_proba(Xc[ix])[:, 1] for s, ix in SPLITS},
                                tune_threshold(y[idx_val], v2)))
    print(ALL_RESULTS[-1].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    del Xc
    gc.collect()
else:
    print("no ProtBert embeddings cached — skipping (run the v1 notebook first to enable)")

# %%
del X, Xtr, Xva
gc.collect()
torch.cuda.empty_cache()

# %% [markdown]
# # PART C — Tier 2: fine-tuning the encoder
#
# Everything so far trains a head on top of a **frozen** encoder, so the representation is
# whatever ESM-2 learned from masked-language-modelling — it was never told what an
# interaction is. Fine-tuning changes that: gradients flow into the top encoder layers, so
# the embedding itself reshapes around the interaction objective.
#
# **Architecture.** Siamese — one shared encoder embeds each protein, then the same
# symmetric combination `[a*b, |a-b|, a+b]` feeds a small head. Because the two proteins are
# still encoded independently, evaluation can embed each unique protein *once* and reuse it
# across all its pairs, which keeps eval cheap.
#
# **What makes this fit on a T4:**
# - Only the top `UNFREEZE_LAYERS` encoder layers get gradients; everything below is frozen
# - Gradient checkpointing trades compute for memory
# - Mixed precision (fp16) with a loss scaler
# - `MAX_LEN_FT = 512` rather than 1024 — attention is quadratic, so this is a 4x saving
# - **Default is ESM-2 150M**, not 650M. A fine-tuned 150M generally beats a frozen 650M,
#   and it actually finishes inside a Colab session. Switch to 650M only with a paid A100.
#
# **Checkpointing every `CKPT_EVERY` steps** — Colab will eventually disconnect you, and
# re-running this cell resumes from the last checkpoint instead of starting over.

# %%
# Imported here rather than relying on Part B, so Part C runs standalone after Part A.
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

if "prep_seq" not in dir():  # Part B defines this; redefine if Part B was skipped
    def prep_seq(seq, model_name, max_len=1024):
        s = seq[:max_len].upper()
        if "prot_bert" in model_name:
            for r in "UZOB":
                s = s.replace(r, "X")
            return " ".join(s)
        return s

FT_MODEL = "facebook/esm2_t30_150M_UR50D"
MAX_LEN_FT = 512
UNFREEZE_LAYERS = 6      # top-N encoder layers to train; raise if VRAM allows
BATCH_PAIRS = 8          # pairs per step (= 16 sequences)
ACCUM = 2                # gradient accumulation -> effective batch 16 pairs
FT_EPOCHS = 2
LR_ENCODER = 1e-5        # low: pretrained weights are fragile
LR_HEAD = 1e-3
CKPT_EVERY = 300
CKPT_PATH = os.path.join(WORK_DIR, "ft_checkpoint.pt")

# %%
from torch.utils.data import Dataset


class PairDS(Dataset):
    def __init__(self, idx):
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = self.idx[i]
        return df.Protein1.iat[r], df.Protein2.iat[r], y[r]


class SiamesePPI(nn.Module):
    def __init__(self, model_name, unfreeze):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_name)
        # use_reentrant=False is required here: the bottom layers are frozen, and the
        # reentrant checkpointer drops gradients when a segment's inputs don't require grad.
        self.enc.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        layers = self.enc.encoder.layer
        for p in self.enc.parameters():
            p.requires_grad = False
        for lyr in layers[-unfreeze:]:            # top-N layers only
            for p in lyr.parameters():
                p.requires_grad = True
        d = self.enc.config.hidden_size * 2       # mean ; max
        self.head = nn.Sequential(
            nn.Linear(d * 3, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 1),
        )
        print(f"trainable: {sum(p.numel() for p in self.parameters() if p.requires_grad)/1e6:.1f}M"
              f" / {sum(p.numel() for p in self.parameters())/1e6:.1f}M params")

    def encode(self, enc):
        h = self.enc(**enc).last_hidden_state
        m = enc["attention_mask"].clone()
        m[:, 0] = 0
        m[torch.arange(m.size(0), device=m.device), enc["attention_mask"].sum(1) - 1] = 0
        mf = m.unsqueeze(-1).to(h.dtype)
        mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
        mx = h.masked_fill(mf == 0, -1e4).max(1).values
        return torch.cat([mean, mx], -1)

    def combine(self, a, b):
        return self.head(torch.cat([a * b, (a - b).abs(), a + b], -1)).squeeze(1)

    def forward(self, e1, e2):
        return self.combine(self.encode(e1), self.encode(e2))


ft_tok = AutoTokenizer.from_pretrained(FT_MODEL)


def tok_batch(ids):
    return ft_tok([prep_seq(SEQ[i], FT_MODEL, MAX_LEN_FT) for i in ids], return_tensors="pt",
                  padding=True, truncation=True, max_length=MAX_LEN_FT + 2).to(device)


# %% [markdown]
# ## Cell C2 — Fine-tuning loop
# Expect roughly **60-90 min per epoch** on a T4. Progress prints every 100 steps with an
# ETA. If you hit CUDA OOM, drop `BATCH_PAIRS` to 4 and raise `ACCUM` to 4 (same effective
# batch, half the peak memory), then re-run — it resumes from the last checkpoint.

# %%
torch.manual_seed(42)
ft = SiamesePPI(FT_MODEL, UNFREEZE_LAYERS).to(device)

enc_params = [p for p in ft.enc.parameters() if p.requires_grad]
ft_opt = torch.optim.AdamW([{"params": enc_params, "lr": LR_ENCODER},
                            {"params": ft.head.parameters(), "lr": LR_HEAD}], weight_decay=0.01)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
ft_loader = DataLoader(PairDS(idx_tr), batch_size=BATCH_PAIRS, shuffle=True,
                       drop_last=True, collate_fn=lambda b: (
                           [x[0] for x in b], [x[1] for x in b],
                           torch.tensor([x[2] for x in b], dtype=torch.float32)))
total_steps = len(ft_loader) * FT_EPOCHS
ft_sched = torch.optim.lr_scheduler.OneCycleLR(
    ft_opt, max_lr=[LR_ENCODER, LR_HEAD], total_steps=total_steps // ACCUM + 1, pct_start=0.1)

start_ep, start_step = 0, 0
if os.path.exists(CKPT_PATH):
    ck = torch.load(CKPT_PATH, map_location=device)
    ft.load_state_dict(ck["model"])
    ft_opt.load_state_dict(ck["opt"])
    ft_sched.load_state_dict(ck["sched"])
    start_ep, start_step = ck["epoch"], ck["step"]
    print(f"resumed from epoch {start_ep}, step {start_step}")

lossf = nn.BCEWithLogitsLoss()
t0 = time.time()
for ep in range(start_ep, FT_EPOCHS):
    ft.train()
    run, seen = 0.0, 0
    for step, (p1, p2, lab) in enumerate(ft_loader):
        if ep == start_ep and step < start_step:
            continue
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logit = ft(tok_batch(p1), tok_batch(p2))
            loss = lossf(logit, lab.to(device)) / ACCUM
        scaler.scale(loss).backward()
        if (step + 1) % ACCUM == 0:
            scaler.unscale_(ft_opt)
            torch.nn.utils.clip_grad_norm_([p for p in ft.parameters() if p.requires_grad], 1.0)
            scaler.step(ft_opt)
            scaler.update()
            ft_opt.zero_grad(set_to_none=True)
            if ft_sched.last_epoch < ft_sched.total_steps - 1:
                ft_sched.step()
        run += loss.item() * ACCUM * len(lab)
        seen += len(lab)
        if (step + 1) % 100 == 0:
            el = time.time() - t0
            frac = (step + 1) / len(ft_loader)
            print(f"  ep{ep+1} step {step+1:,}/{len(ft_loader):,} | loss {run/seen:.4f} "
                  f"| {el/60:.1f}m | eta this epoch {el/frac*(1-frac)/60:.0f}m")
        if (step + 1) % CKPT_EVERY == 0:
            torch.save({"model": ft.state_dict(), "opt": ft_opt.state_dict(),
                        "sched": ft_sched.state_dict(), "epoch": ep, "step": step + 1}, CKPT_PATH)
    start_step = 0
    torch.save({"model": ft.state_dict(), "opt": ft_opt.state_dict(),
                "sched": ft_sched.state_dict(), "epoch": ep + 1, "step": 0}, CKPT_PATH)
    print(f"epoch {ep+1} done | train loss {run/max(seen,1):.4f} | {(time.time()-t0)/60:.0f}m total")

# %% [markdown]
# ## Cell C3 — Evaluate the fine-tuned model
# Because the encoder is siamese, we embed each unique protein once with the fine-tuned
# weights and then apply the head to every pair — far cheaper than re-encoding both
# proteins for all 24,620 evaluation pairs.

# %%
@torch.no_grad()
def ft_embed_unique(ids):
    ft.eval()
    out, order = {}, sorted(ids, key=lambda i: -len(SEQ[i]))
    bs, buf = 16, []
    for k, pid in enumerate(order):
        buf.append(pid)
        if len(buf) == bs or k == len(order) - 1:
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                v = ft.encode(tok_batch(buf)).float()
            for pid2, vec in zip(buf, v):
                out[pid2] = vec
            buf = []
    return out


need = sorted({p for _, ix in SPLITS for r in ix for p in (df.Protein1.iat[r], df.Protein2.iat[r])}
              | {p for r in idx_val for p in (df.Protein1.iat[r], df.Protein2.iat[r])})
print(f"embedding {len(need):,} unique proteins with the fine-tuned encoder...")
t0 = time.time()
ft_emb = ft_embed_unique(need)
print(f"done in {(time.time()-t0)/60:.1f}m")


@torch.no_grad()
def ft_predict(ix):
    ft.eval()
    out = []
    for i in range(0, len(ix), 2048):
        chunk = ix[i:i + 2048]
        a = torch.stack([ft_emb[df.Protein1.iat[r]] for r in chunk])
        b = torch.stack([ft_emb[df.Protein2.iat[r]] for r in chunk])
        out.append(torch.sigmoid(ft.combine(a, b)).cpu().numpy())
    return np.concatenate(out)


ft_val = ft_predict(idx_val)
ft_preds = {s: ft_predict(ix) for s, ix in SPLITS}
ALL_RESULTS.append(evaluate("ESM2-150M fine-tuned (Tier 2)", ft_preds,
                            tune_threshold(y[idx_val], ft_val)))
print(ALL_RESULTS[-1].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nConfusion matrix, C3:")
print(confusion_matrix(y[idx_c3], (ft_preds["C3"] >= tune_threshold(y[idx_val], ft_val)).astype(int)))

# %% [markdown]
# # PART D — Comparison and diagnostics

# %% [markdown]
# ## Cell D1 — Everything side by side
# Your v1 ProtBert numbers are hard-coded in for reference.

# %%
V1 = pd.DataFrame([
    {"model": "ProtBert + MLP (v1)", "split": "C1", "n": 2821, "AUROC": .7940, "AUPRC": .7948,
     "Acc": .7221, "Prec": .7189, "Recall": .7311, "F1": .7249, "MCC": .4442},
    {"model": "ProtBert + MLP (v1)", "split": "C2", "n": 18667, "AUROC": .7639, "AUPRC": .7564,
     "Acc": .6933, "Prec": .6998, "Recall": .6743, "F1": .6868, "MCC": .3868},
    {"model": "ProtBert + MLP (v1)", "split": "C3", "n": 3132, "AUROC": .7494, "AUPRC": .7490,
     "Acc": .6826, "Prec": .6935, "Recall": .6509, "F1": .6715, "MCC": .3658},
])
final = pd.concat([V1] + ALL_RESULTS, ignore_index=True)

for metric in ("AUROC", "AUPRC", "MCC"):
    print(f"\n=== {metric} ===")
    print(final.pivot(index="model", columns="split", values=metric)
          .to_string(float_format=lambda v: f"{v:.4f}"))

base = final[(final.model == "ProtBert + MLP (v1)") & (final.split == "C3")].AUROC.iat[0]
print(f"\nGain over v1 on C3 (the honest split), AUROC {base:.4f}:")
for m in final.model.unique():
    if m != "ProtBert + MLP (v1)":
        v = final[(final.model == m) & (final.split == "C3")].AUROC.iat[0]
        print(f"  {m:<32} {v:.4f}  ({v-base:+.4f})")

final.to_csv(os.path.join(WORK_DIR, "v2_comparison.csv"), index=False)

# %% [markdown]
# ## Cell D2 — Leakage check
# The decisive diagnostic. A degree/frequency baseline uses only how often each protein
# appears in the **training** pairs — no sequence information at all. If it rivals the real
# models on C1, that split is measuring topology memorisation. On C3 it must collapse to
# ~0.5, because unseen proteins have no training degree.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

tr_deg = pd.concat([df.iloc[idx_tr].Protein1, df.iloc[idx_tr].Protein2]).value_counts()
tr_pos = pd.concat([df.iloc[idx_tr][y[idx_tr] == 1].Protein1,
                    df.iloc[idx_tr][y[idx_tr] == 1].Protein2]).value_counts()
D = np.stack([[tr_deg.get(a, 0), tr_deg.get(b, 0), tr_pos.get(a, 0), tr_pos.get(b, 0)]
              for a, b in zip(df.Protein1, df.Protein2)]).astype(np.float32)
Df = np.column_stack([D[:, :2].min(1), D[:, :2].max(1), D[:, 2:].min(1), D[:, 2:].max(1)])
mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Df[idx_tr], y[idx_tr])
print("degree/frequency baseline (no sequence information at all):")
for s, ix in SPLITS:
    print(f"  {s}: AUROC {roc_auc_score(y[ix], mdl.predict_proba(Df[ix])[:, 1]):.4f}")

# %% [markdown]
# ## Cell D3 — Plots

# %%
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve

curves = [("ProtBert v1 (reference)", None), ("ESM2 ensemble (T1)", ens_preds),
          ("ESM2 fine-tuned (T2)", ft_preds if "ft_preds" in dir() else None)]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for j, (sname, ix) in enumerate(SPLITS):
    for nm, pr in curves:
        if pr is None:
            continue
        fpr, tpr, _ = roc_curve(y[ix], pr[sname])
        ax[j].plot(fpr, tpr, label=f"{nm} — {roc_auc_score(y[ix], pr[sname]):.3f}")
    ax[j].plot([0, 1], [0, 1], "k--", lw=.8)
    ax[j].set(title=f"{sname} ({len(ix):,} pairs)", xlabel="FPR", ylabel="TPR")
    ax[j].legend(fontsize=8)
    ax[j].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(WORK_DIR, "v2_roc_by_split.png"), dpi=150)
plt.show()

# %% [markdown]
# ## Cell D4 — Save and download
# `/content` is wiped on disconnect — download these before closing the tab.

# %%
torch.save({"head": ft.head.state_dict() if "ft" in dir() else None,
            "model_name": FT_MODEL, "max_len": MAX_LEN_FT},
           os.path.join(WORK_DIR, "ppi_v2_head.pt"))
print(sorted(os.listdir(WORK_DIR)))

# from google.colab import files
# files.download(os.path.join(WORK_DIR, "v2_comparison.csv"))
# files.download(os.path.join(WORK_DIR, "v2_roc_by_split.png"))

# %% [markdown]
# ## Reading the outcome
#
# - **C3 is the number that counts.** C1 flatters every model equally; the gap between C1
#   and C3 tells you how much of the score is protein memorisation.
# - **If Tier 2 beats Tier 1 by a lot**, the frozen representation was the bottleneck and
#   more fine-tuning (more layers, more epochs, the 650M model on an A100) will keep paying.
# - **If Tier 2 barely moves**, the bottleneck is the independent-encoding assumption, not
#   the representation — Tier 3 (cross-attention between the two proteins' residues) is the
#   remaining lever.
# - **If the degree baseline in D2 is high on C1 but ~0.5 on C3**, that confirms the
#   negatives are randomly sampled. Some of those "negatives" are likely real interactions
#   never tested in the lab, which caps how high C3 can honestly go regardless of model.
