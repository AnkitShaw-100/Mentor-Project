# %% [markdown]
# # TUnA on the shared evaluation subset
#
# TUnA is a **trained** transformer that predicts protein interaction from sequence, and it
# reports an **uncertainty** beside every probability — that second number is the thing it
# is known for, and nothing else in this project produces one.
#
# Same 8,628 pairs as D-SCRIPT and ESM-2, fixed by
# `2027/comparison/comparison_subset.tsv`, so the three are directly comparable.
#
# Three things worth knowing before it runs.
#
# **Which repository.** The original `Wang-lab-UCSD/TUnA` expects its own Bernett directory
# layout, hardcoded paths, and a single 23 GB embedding dictionary loaded whole into RAM.
# This notebook uses **TUnA-R**, the authors' rewritten version, whose `predict_pairs` takes
# sequence pairs directly. Same model, workable interface.
#
# **Contamination, again.** The released weights were trained on the Bernett human
# gold-standard set. Some of these proteins were probably in it, so a strong result here is
# not by itself evidence of generalisation. The comparison notebook says so plainly.
#
# **Memory.** TUnA-R keeps every embedding it computes in a dictionary in RAM, and its own
# README warns about this. For all 9,386 proteins that is around 12 GB, more than free
# Colab has. Step 6 works in chunks and throws the store away between them.

# %% [markdown]
# ## Step 1 — GPU
#
# Strongly recommended. Set *Runtime → Change runtime type → T4 GPU → Save* if this says no
# GPU, wait for the reconnect, then run the cell again.

# %%
import subprocess

try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                          "--format=csv,noheader"], capture_output=True,
                         text=True, check=True).stdout.strip())
    DEVICE = "cuda"
except Exception:
    print("no GPU — this will work but will be slow")
    DEVICE = "cpu"

print(f"\ndevice: {DEVICE}")

# %% [markdown]
# ## Step 2 — Install TUnA-R
#
# TUnA-R's `pyproject.toml` asks for Python 3.13 and Colab is older, so `pip install .`
# would be refused over a version bound the code itself does not need. The package is
# installed the long way instead: dependencies first, then the source directory put on
# `sys.path` directly.
#
# If this breaks after an upstream change, that is what to look at first.

# %%
import sys

!git clone -q https://github.com/young-su-ko/TUnA-R.git /content/TUnA-R
!pip install -q fair-esm "huggingface_hub>=0.23" pyyaml
!pip install -q git+https://github.com/jlparkI/uncertaintyAwareDeepLearn@0.0.5

sys.path.insert(0, "/content/TUnA-R/src")

from tuna.inference.embeddings import EmbeddingStore
from tuna.inference.pipeline import InferencePipeline
from tuna.inference.predictor import Predictor

print("\nTUnA-R imported")

# %% [markdown]
# ## Step 3 — Drive and paths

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
SCORE_DIR = f"{BASE}/scores"
os.makedirs(SCORE_DIR, exist_ok=True)

SCORE_PATH = f"{SCORE_DIR}/tuna_scores.csv"
MANIFEST_PATH = f"{SCORE_DIR}/tuna_scores.json"

print(f"scores : {SCORE_PATH}")
print(f"exists : {os.path.exists(SCORE_PATH)}")

# %% [markdown]
# ## Step 4 — The pairs
#
# Downloaded from the public repository, same two files the other notebooks use.

# %%
import urllib.request

REPO = "https://raw.githubusercontent.com/AnkitShaw-100/Mentor-Project/main"
FILES = {"merged_interactions.tsv": f"{REPO}/merged_interactions.tsv",
         "comparison_subset.tsv": f"{REPO}/2027/comparison/comparison_subset.tsv"}

for name, url in FILES.items():
    dest = f"/content/{name}"
    if os.path.exists(dest):
        print(f"{name}: already here")
        continue
    print(f"downloading {name} ...")
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        expected = int(r.headers.get("Content-Length", 0))
        got = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            print(f"\r  {got / 1e6:5.0f} MB", end="", flush=True)
    print()
    assert not expected or got == expected, (
        f"got {got:,} bytes but the server promised {expected:,} — "
        "the download was cut short, run this cell again")

full = pd.read_csv("/content/merged_interactions.tsv", sep="\t")
sub = pd.read_csv("/content/comparison_subset.tsv", sep="\t")

SEQ = {}
for a, b, sa, sb in full[["Protein1", "Protein2", "Sequence1", "Sequence2"]].itertuples(index=False):
    SEQ.setdefault(a, sa)
    SEQ.setdefault(b, sb)

proteins = sorted(set(sub.Protein1) | set(sub.Protein2))
missing = [p for p in proteins if p not in SEQ]
assert not missing, f"{len(missing)} proteins have no sequence, e.g. {missing[:3]}"

print(f"\npairs    : {len(sub):,}")
print(f"proteins : {len(proteins):,}")
print(sub.groupby("Split").agg(pairs=("Label", "size"),
                               interacting=("Label", "mean")).to_string())

# %% [markdown]
# ## Step 5 — Load the model and check it is real
#
# TUnA-R offers four checkpoints and warns in its own source that everything except
# `"tuna"` is known to be wrong on Hugging Face, so `"tuna"` is the only one used here.
#
# Four checks before the long step:
#
# 1. The weights download and load.
# 2. Probabilities land inside `[0, 1]`.
# 3. They are not all the same value — a model stuck on one answer scores 0.5 AUROC and
#    looks like a weak result rather than a broken one.
# 4. The uncertainty matches its own definition, `(1 - p) * p / 0.25`. This is the number
#    TUnA exists for, so it is worth confirming rather than trusting.

# %%
predictor = Predictor.from_pretrained("tuna", device=DEVICE)
pipeline = InferencePipeline(predictor)

probe = proteins[:4]
probe_pairs = [(SEQ[probe[0]][:600], SEQ[probe[1]][:600]),
               (SEQ[probe[1]][:600], SEQ[probe[0]][:600]),
               (SEQ[probe[2]][:600], SEQ[probe[3]][:600])]
out = pipeline.predict_pairs(probe_pairs, batch_size=4)
print("\nraw output:", out)

p = np.array([o[0] for o in out], dtype=float)
u = np.array([o[1] for o in out], dtype=float)

checks = {
    "one result per pair": len(out) == len(probe_pairs),
    "probabilities are in [0, 1]": bool(((p >= 0) & (p <= 1)).all()),
    "probabilities are not all identical": bool(p.std() > 1e-9),
    "uncertainty matches (1-p)*p/0.25": bool(np.allclose(u, (1 - p) * p / 0.25, atol=1e-5)),
}
swap_gap = float(abs(p[0] - p[1]))

for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
print(f"  [info] change when the pair is swapped: {swap_gap:.4f}")
assert all(checks.values()), "the model did not behave as expected — stop and read the output above"
print("\nmodel looks genuine, going on to the long step")

# %% [markdown]
# ## Step 6 — Score every pair, in chunks
#
# `predict_pairs` embeds every unique sequence it is handed and keeps all of them. Handing
# it all 8,628 pairs at once would need roughly 12 GB of RAM and Colab would kill the
# session, so the pairs go through in chunks with a **fresh `EmbeddingStore` each time**.
# Sequences shared between chunks get embedded twice; that is the cost of staying inside
# memory.
#
# Sequences are cut at `MAX_LEN`. TUnA was trained on 512-residue crops and its own
# preprocessing dropped anything over 1,500, so 1,500 is the cap here. It affects 5.3% of
# the subset and the count goes into the manifest. Without a cap the 34,350-residue protein
# would put a 34,000-token sequence through attention, which grows with the square of
# length.
#
# Progress is written to Drive after every chunk. Re-run the cell after a disconnect and it
# continues.

# %%
CHUNK_PAIRS = 400
MAX_LEN = 1500
BATCH = 16

done = pd.read_csv(SCORE_PATH) if os.path.exists(SCORE_PATH) else pd.DataFrame(
    columns=["Protein1", "Protein2", "score", "uncertainty"])
have = set(zip(done.Protein1, done.Protein2))
todo = sub[~sub.apply(lambda r: (r.Protein1, r.Protein2) in have, axis=1)].reset_index(drop=True)
print(f"already scored: {len(done):,} | still to do: {len(todo):,}")

truncated = {p for p in proteins if len(SEQ[p]) > MAX_LEN}
n_chunks = int(np.ceil(len(todo) / CHUNK_PAIRS)) if len(todo) else 0
t_start = time.time()

for c in range(n_chunks):
    part = todo.iloc[c * CHUNK_PAIRS:(c + 1) * CHUNK_PAIRS]
    pairs = [(SEQ[a][:MAX_LEN], SEQ[b][:MAX_LEN])
             for a, b in zip(part.Protein1, part.Protein2)]

    pipeline.store = EmbeddingStore()      # drop the previous chunk's embeddings
    t0 = time.time()
    out = pipeline.predict_pairs(pairs, batch_size=BATCH)

    got = pd.DataFrame({
        "Protein1": part.Protein1.to_numpy(),
        "Protein2": part.Protein2.to_numpy(),
        "score": [float(o[0]) for o in out],
        "uncertainty": [float(o[1]) for o in out],
    })
    done = pd.concat([done, got], ignore_index=True)
    done.to_csv(SCORE_PATH, index=False)

    el = time.time() - t_start
    eta = el / (c + 1) * (n_chunks - c - 1)
    print(f"chunk {c + 1:>3}/{n_chunks} | {len(pairs):>4} pairs | "
          f"{time.time() - t0:>5.0f}s | total {len(done):>6,} | ETA {eta / 60:>5.1f} min")

print(f"\nfinished in {(time.time() - t_start) / 60:.1f} min")
print(f"sequences cut at {MAX_LEN:,}: {len(truncated)} of {len(proteins)}")

# %% [markdown]
# ## Step 7 — Check the scores
#
# Completeness first, then a look at the uncertainty, since it is the part of TUnA's output
# that nothing else here produces: if the model is behaving, pairs it is unsure about
# should be the ones it gets wrong more often.

# %%
scores = pd.read_csv(SCORE_PATH).drop_duplicates(["Protein1", "Protein2"])
merged = sub.merge(scores, on=["Protein1", "Protein2"], how="left")

ok = {
    "every pair has a score": bool(merged.score.notna().all()),
    "no pair scored twice": len(scores) == len(scores.drop_duplicates(["Protein1", "Protein2"])),
    "scores are probabilities": bool(merged.score.dropna().between(0, 1).all()),
    "count matches the subset": len(merged) == len(sub),
}
for k, v in ok.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
assert all(ok.values()), "the score file is incomplete — run Step 6 again, it resumes"

correct = (merged.score >= 0.5).astype(int) == merged.Label
q = pd.qcut(merged.uncertainty, 4, labels=["most sure", "", " ", "least sure"],
            duplicates="drop")
print("\naccuracy by how sure the model was:")
print(correct.groupby(q, observed=False).agg(["mean", "size"]).round(3).to_string())
print("\nIf accuracy falls from the sure group to the unsure group, the uncertainty is "
      "carrying real information.")

manifest = {
    "model": "TUnA (tuna checkpoint, via TUnA-R)",
    "library": "TUnA-R",
    "encoder": "esm2_t30_150M_UR50D, layer 30, per-residue",
    "trained_by_us": False,
    "pretrained_on": "Bernett human gold-standard PPI set",
    "pairs_scored": int(len(scores)),
    "proteins": len(proteins),
    "max_len": MAX_LEN,
    "sequences_truncated": len(truncated),
    "chunk_pairs": CHUNK_PAIRS,
    "subset_file": "comparison_subset.tsv",
    "swap_gap_probe": swap_gap,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
with open(MANIFEST_PATH, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"\nsaved {SCORE_PATH}")
print(json.dumps(manifest, indent=2))
print("\nNow run 02_results.ipynb.")
