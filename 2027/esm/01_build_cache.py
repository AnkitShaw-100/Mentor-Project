# %% [markdown]
# # 1 — Build the ESM-2 embedding cache
#
# **Run this once.** It turns every protein in the dataset into a vector and saves those
# vectors to your Google Drive. Everything after this reads the saved file instead of the
# model, so experiments take a minute instead of an hour.
#
# | | |
# |---|---|
# | **Needs** | T4 GPU — *Runtime → Change runtime type → T4 GPU → Save* |
# | **Takes** | ~30–60 min, almost all of it Step 6 |
# | **Produces** | `MyDrive/ppi_2027/cache/esm2_650M_meanmax.npz` (~93 MB) |
#
# **Nothing is trained here.** ESM-2 is used exactly as Meta released it — the weights are
# frozen and no classifier is added. Step 5 proves the downloaded weights are genuine before
# any time is spent on Step 6.
#
# If the session disconnects, just run the cells again: Step 6 picks up where it stopped,
# because progress is saved to Drive as it goes.

# %% [markdown]
# ## Step 1 — Check the GPU
#
# Without a GPU, Step 6 would take days instead of minutes. If this cell says NO GPU, fix the
# runtime before going further: *Runtime → Change runtime type → **T4 GPU** → Save*, wait for
# the top-right corner to finish reconnecting, then run this cell again.

# %%
import subprocess

import torch

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"GPU READY : {torch.cuda.get_device_name(0)}")
    print(f"memory    : {free / 1e9:.1f} free of {total / 1e9:.1f} GB")
    print(f"torch     : {torch.__version__}")
else:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stderr.strip())
    print("\n" + "=" * 68)
    print("NO GPU — STOP HERE.")
    print("Runtime -> Change runtime type -> T4 GPU -> Save, wait for it to")
    print("reconnect, then run this cell again.")
    print("=" * 68)

# %% [markdown]
# ## Step 2 — Install fair-esm
#
# Colab already has torch, numpy and pandas. `fair-esm` is Meta's own package for ESM models;
# it is what downloads and runs ESM-2.

# %%
!pip install -q fair-esm

# %% [markdown]
# ## Step 3 — Connect Google Drive
#
# The cache **must** go to Drive. Colab wipes `/content` when the session ends, so a cache
# written there would be lost and Step 6 would have to run again from scratch.
#
# A permission pop-up appears the first time — allow it.

# %%
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from google.colab import drive

drive.mount("/content/drive")

BASE = "/content/drive/MyDrive/ppi_2027"
CACHE_DIR = f"{BASE}/cache"
os.makedirs(CACHE_DIR, exist_ok=True)

CACHE_PATH = f"{CACHE_DIR}/esm2_650M_meanmax.npz"
MANIFEST_PATH = f"{CACHE_DIR}/esm2_650M_meanmax.json"

print("cache folder :", CACHE_DIR)
print("cache file   :", CACHE_PATH)
print("exists       :", os.path.exists(CACHE_PATH))

# %% [markdown]
# ## Step 4 — Load the dataset
#
# **Nothing to do here — just run the cell.** The dataset lives in the same public GitHub
# repository as this notebook, so Colab downloads it straight from there (59 MB, about half a
# minute). No upload, no file picker, no path to type.
#
# The dropdown has two fallbacks if you ever need them:
#
# | Choice | When |
# |---|---|
# | **GitHub (automatic)** | the default — nothing to do |
# | **Google Drive** | you keep your own copy in Drive; it is searched for by name |
# | **Upload from my computer** | offline, or you are using a modified dataset |
#
# A protein that appears in many pairs is stored once here, which is why 50,000 pairs come
# down to about 18,000 proteins — and why Step 6 is 5.5× shorter than it could have been.

# %%
# @title Where should merged_interactions.tsv come from?
DATA_SOURCE = "GitHub (automatic)"  # @param ["GitHub (automatic)", "Google Drive", "Upload from my computer"]

import urllib.request

FILENAME = "merged_interactions.tsv"
GITHUB_URL = ("https://raw.githubusercontent.com/AnkitShaw-100/Mentor-Project/"
              f"main/{FILENAME}")

if DATA_SOURCE == "GitHub (automatic)":
    DATA_PATH = f"/content/{FILENAME}"
    if os.path.exists(DATA_PATH):
        print("already downloaded this session, reusing it")
    else:
        print(f"downloading from GitHub ...\n  {GITHUB_URL}")
        t0 = time.time()
        with urllib.request.urlopen(GITHUB_URL, timeout=120) as r, open(DATA_PATH, "wb") as f:
            expected = int(r.headers.get("Content-Length", 0))
            got = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                pct = f"{got / expected:5.1%}" if expected else ""
                print(f"\r  {got / 1e6:5.0f} MB {pct}", end="", flush=True)
        print(f"\n  done in {time.time() - t0:.0f}s")
        assert not expected or got == expected, (
            f"got {got:,} bytes but the server promised {expected:,} — "
            "the download was cut short, run this cell again")

elif DATA_SOURCE == "Google Drive":
    import glob

    hits = sorted(glob.glob(f"/content/drive/MyDrive/**/{FILENAME}", recursive=True), key=len)
    assert hits, (f"{FILENAME} not found anywhere in your Drive.\n"
                  "Switch the dropdown to 'GitHub (automatic)'.")
    DATA_PATH = hits[0]
    if len(hits) > 1:
        print(f"found {len(hits)} copies, using the one closest to the Drive root")

else:
    DATA_PATH = f"/content/{FILENAME}"
    if not os.path.exists(DATA_PATH):
        from google.colab import files

        print(f"Click 'Choose Files' and pick {FILENAME} ...")
        up = files.upload()
        assert up, "nothing was uploaded — run this cell again"
        name = next(iter(up))
        if name != FILENAME:
            os.rename(name, FILENAME)

print(f"\ndataset: {DATA_PATH} ({os.path.getsize(DATA_PATH) / 1e6:.0f} MB)\n")

df = pd.read_csv(DATA_PATH, sep="\t")
print("pairs  :", f"{len(df):,}")
print(df.Label.value_counts().rename({1: "interacting", 0: "not interacting"}).to_string())

# One row per unique protein: a protein in 109 pairs is embedded once, not 109 times.
stacked = pd.concat([
    df[["Protein1", "Sequence1"]].rename(columns={"Protein1": "id", "Sequence1": "seq"}),
    df[["Protein2", "Sequence2"]].rename(columns={"Protein2": "id", "Sequence2": "seq"}),
])
proteins = stacked.drop_duplicates("id").reset_index(drop=True)
lengths = proteins.seq.str.len()

print(f"\nunique proteins : {len(proteins):,}  "
      f"(from {2 * len(df):,} pair slots — {2 * len(df) / len(proteins):.1f}x saving)")
print(f"length median   : {lengths.median():.0f}   longest: {lengths.max():,}")
print(f"longer than 1022 residues: {(lengths > 1022).mean():.1%} (these get truncated)")

# %% [markdown]
# ## Step 5 — Download ESM-2 650M and prove it is genuine
#
# The weights (~2.5 GB) download on the first run and are then cached by Colab for the rest of
# the session.
#
# **Why verify?** A truncated download can still load, and a model with random weights still
# produces output of the right shape — you would only notice hours later, from nonsense
# results. So besides checking the architecture, this runs two **functional** tests:
#
# | Test | What it proves |
# |---|---|
# | **Masked-residue recovery** | Residues are hidden in real proteins from your dataset and the model must name them. Random weights score ~5% (1 in 20). Real ESM-2 scores far higher. |
# | **Embedding sanity** | A protein must land closer to a lightly mutated copy of itself than to an unrelated protein. |

# %%
import esm

MODEL_NAME = "esm2_t33_650M_UR50D"
EXPECTED = {"layers": 33, "embed_dim": 1280, "params_millions": 652}

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)

print(f"loading {MODEL_NAME} (first run downloads ~2.5 GB) ...")
t0 = time.time()
model, alphabet = getattr(esm.pretrained, MODEL_NAME)()
model = model.to(device).eval()
convert = alphabet.get_batch_converter()
LAYER = model.num_layers
print(f"  loaded in {time.time() - t0:.0f}s on {device}\n")

checks = {}


def record(name, ok, detail=""):
    checks[name] = ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# --- architecture -----------------------------------------------------------
millions = sum(p.numel() for p in model.parameters()) / 1e6
print("1. Architecture")
print(f"     layers {model.num_layers} | embed dim {model.embed_dim} | {millions:.1f}M parameters")
record("architecture matches ESM-2 650M",
       model.num_layers == EXPECTED["layers"]
       and model.embed_dim == EXPECTED["embed_dim"]
       and abs(millions - EXPECTED["params_millions"]) < 1.0,
       f"expected {EXPECTED['layers']} / {EXPECTED['embed_dim']}-d / ~{EXPECTED['params_millions']}M")

print("\n2. Vocabulary")
record("all 20 amino acids present", set("ACDEFGHIKLMNPQRSTVWY") <= set(alphabet.tok_to_idx),
       f"{len(alphabet.tok_to_idx)} tokens, mask id {alphabet.mask_idx}")

# --- masked-residue recovery ------------------------------------------------
print("\n3. Masked-residue recovery (the real test)")
test_seqs = (proteins[lengths.between(90, 260)].sort_values("id").seq.head(4).tolist())
hits = total = 0
for i, seq in enumerate(test_seqs, 1):
    _, _, toks = convert([("p", seq)])
    toks = toks.to(device)
    spots = torch.arange(1, toks.shape[1] - 1, 7, device=device)   # every 7th residue
    truth = toks[0, spots].clone()
    toks[0, spots] = alphabet.mask_idx

    guess = model(toks)["logits"][0, spots].argmax(-1)
    hit = int((guess == truth).sum())
    hits, total = hits + hit, total + len(spots)
    print(f"     protein {i} ({len(seq)} aa): {hit}/{len(spots)} correct ({hit / len(spots):.0%})")

accuracy = hits / total
print(f"     overall: {hits}/{total} = {accuracy:.1%}   (random guessing ~5%)")
record("masked recovery far above chance", accuracy > 0.25, f"{accuracy:.1%}")

# --- embedding sanity -------------------------------------------------------
print("\n4. Embedding sanity")


def embed_one(seq):
    _, _, toks = convert([("p", seq)])
    reps = model(toks.to(device), repr_layers=[LAYER])["representations"][LAYER]
    return reps[0, 1:len(seq) + 1].mean(0)


base = test_seqs[0]
mutated = list(base)
for pos in torch.randint(0, len(base), (5,), generator=torch.Generator().manual_seed(0)).tolist():
    mutated[pos] = "A" if mutated[pos] != "A" else "G"

v_base, v_mut, v_other = embed_one(base), embed_one("".join(mutated)), embed_one(test_seqs[1])
cos = torch.nn.functional.cosine_similarity
same = float(cos(v_base, v_mut, dim=0))
diff = float(cos(v_base, v_other, dim=0))
print(f"     vs mutated copy of itself : {same:.4f}")
print(f"     vs an unrelated protein   : {diff:.4f}")
record("mutated copy is the closer one", same > diff, f"{same:.4f} > {diff:.4f}")

# --- summary ----------------------------------------------------------------
print("\n" + "=" * 68)
print(f"{sum(checks.values())}/{len(checks)} checks passed")
print("=" * 68)
assert all(checks.values()), "VERIFICATION FAILED — restart the runtime and run Step 5 again"
print("\nESM-2 650M is genuine and working. Safe to continue.")

# %% [markdown]
# ## Step 6 — Embed every protein ⏱ the slow part
#
# ESM-2 gives 1280 numbers **per residue**. We need one fixed-size vector **per protein**, so
# the residues are pooled two ways and both are kept:
#
# | Pooling | What it captures |
# |---|---|
# | **mean** | the protein's overall character — the usual choice |
# | **max** | the strongest signal at any single residue — survives averaging-out |
#
# Keeping both costs twice the disk (93 MB instead of 46 MB, nothing for Drive) and means a
# later experiment can try either one **without running this hour again**.
#
# Three things make this as fast and safe as it can be:
#
# - **Length-sorted batches** so little padding is wasted, with the longest proteins first —
#   if memory is going to run out, it happens in the first minute, not at 90%.
# - **Truncation at 1022 residues**, since ESM-2 reads 1024 tokens and two are `<cls>`/`<eos>`.
# - **Saving to Drive every 25 batches**, so a disconnect costs seconds, not the whole run.
#
# If you see `CUDA out of memory`, lower `TOKEN_BUDGET` to 4096 and run the cell again.

# %%
MAX_RESIDUES = 1022
TOKEN_BUDGET = 8192

# Resume anything already done.
done_mean, done_max = {}, {}
if os.path.exists(CACHE_PATH):
    saved = np.load(CACHE_PATH, allow_pickle=True)
    done_mean = dict(zip(saved["ids"], saved["mean"]))
    done_max = dict(zip(saved["ids"], saved["max"]))
    print(f"resuming — {len(done_mean):,} proteins already cached")

todo = [(p, s[:MAX_RESIDUES].upper())
        for p, s in zip(proteins.id, proteins.seq) if p not in done_mean]

if not todo:
    print("every protein is already cached — nothing to do")
else:
    todo.sort(key=lambda kv: -len(kv[1]))          # longest first: fail fast on OOM

    batches, current, longest = [], [], 0
    for pid, seq in todo:
        n = len(seq) + 2
        if current and max(longest, n) * (len(current) + 1) > TOKEN_BUDGET:
            batches.append(current)
            current, longest = [(pid, seq)], n
        else:
            current.append((pid, seq))
            longest = max(longest, n)
    if current:
        batches.append(current)

    print(f"{len(todo):,} proteins to embed in {len(batches):,} batches\n")
    started = time.time()

    for i, batch in enumerate(batches, 1):
        _, _, toks = convert(batch)
        toks = toks.to(device)

        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            reps = model(toks, repr_layers=[LAYER])["representations"][LAYER]
        reps = reps.float()

        # Average and maximise over real residues only — never over <cls>, <eos> or padding.
        keep = ((toks != alphabet.padding_idx)
                & (toks != alphabet.cls_idx)
                & (toks != alphabet.eos_idx)).unsqueeze(-1)
        mean_vec = (reps * keep).sum(1) / keep.sum(1).clamp(min=1)
        max_vec = reps.masked_fill(~keep, float("-inf")).max(1).values

        for (pid, _), m, x in zip(batch, mean_vec.cpu().numpy().astype(np.float16),
                                  max_vec.cpu().numpy().astype(np.float16)):
            done_mean[pid], done_max[pid] = m, x

        if i % 25 == 0 or i == len(batches):
            ids = list(done_mean)
            np.savez_compressed(CACHE_PATH, ids=np.array(ids),
                                mean=np.stack([done_mean[p] for p in ids]),
                                max=np.stack([done_max[p] for p in ids]))
            elapsed = time.time() - started
            pct = i / len(batches)
            print(f"  batch {i:>5,}/{len(batches):,} | {len(done_mean):>6,} cached "
                  f"| {elapsed / 60:5.1f} min | eta {elapsed / pct * (1 - pct) / 60:5.1f} min")

    print(f"\ndone in {(time.time() - started) / 60:.1f} min")

# %% [markdown]
# ## Step 7 — Write the manifest and re-check the cache
#
# The manifest is a small JSON file saved next to the cache recording exactly how it was
# built — model, layer, truncation limit, pooling, protein count, date. Six months from now
# that file is the difference between trusting the cache and rebuilding it.
#
# The cache is then loaded back from Drive and checked, so you leave knowing the saved file is
# complete and readable — not just that the run finished.

# %%
manifest = {
    "model": MODEL_NAME,
    "layer": LAYER,
    "embed_dim": int(model.embed_dim),
    "max_residues": MAX_RESIDUES,
    "pooling": ["mean", "max"],
    "dtype": "float16",
    "n_proteins": len(done_mean),
    "dataset_file": os.path.basename(DATA_PATH),
    "dataset_pairs": int(len(df)),
    "trained_by_us": False,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
with open(MANIFEST_PATH, "w") as f:
    json.dump(manifest, f, indent=2)

reloaded = np.load(CACHE_PATH, allow_pickle=True)
ids, mean_arr, max_arr = reloaded["ids"], reloaded["mean"], reloaded["max"]

ok = {
    "every protein cached": len(ids) == len(proteins),
    "no duplicate ids": len(set(ids)) == len(ids),
    "ids match the dataset": set(ids) == set(proteins.id),
    "mean has the right shape": mean_arr.shape == (len(proteins), model.embed_dim),
    "max has the right shape": max_arr.shape == (len(proteins), model.embed_dim),
    "no NaN or infinity": bool(np.isfinite(mean_arr).all() and np.isfinite(max_arr).all()),
}
for name, passed in ok.items():
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")

size_mb = os.path.getsize(CACHE_PATH) / 1e6
print(f"\ncache    : {CACHE_PATH}  ({size_mb:.0f} MB)")
print(f"manifest : {MANIFEST_PATH}")
print(json.dumps(manifest, indent=2))
assert all(ok.values()), "the cache is incomplete — run Step 6 again"

# %% [markdown]
# ## Done
#
# The expensive part is over and its result is safe in Drive.
#
# **Next:** open `02_use_cache.ipynb`. It loads this file and gets results in about a minute —
# no GPU, no model, no waiting. You never need to run this notebook again unless the dataset
# changes or you want a different model or truncation limit.
