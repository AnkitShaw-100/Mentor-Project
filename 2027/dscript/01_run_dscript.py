# %% [markdown]
# # D-SCRIPT on the shared evaluation subset
#
# D-SCRIPT is a **trained** model. That is the whole point of running it here: the ESM-2
# notebooks in `2027/esm/` train nothing and score 0.609 on C3, and this notebook measures
# what a model that *was* trained on protein interactions reaches on exactly the same pairs.
#
# Two things to keep in mind while this runs.
#
# **This is not a like-for-like comparison, and it is not meant to be.** D-SCRIPT's weights
# were trained on human protein interactions. Some of the proteins in this subset may have
# been in its training set, so part of any advantage it shows could be memorisation rather
# than understanding. Step 7 measures that overlap instead of guessing at it.
#
# **Only 8,628 pairs are scored, not all 50,000.** D-SCRIPT stores a full per-residue
# embedding for every protein — roughly 6,165 numbers per residue, in float32. For all
# 18,179 proteins that file would be 145-260 GB, against about 107 GB of disk on free
# Colab. `2027/comparison/comparison_subset.tsv` fixes which 8,628 pairs all three models
# are scored on: every C3 pair, plus an equal random sample of C1 and C2.

# %% [markdown]
# ## Step 1 — GPU
#
# A GPU is optional for D-SCRIPT but makes the embedding step far faster. If this says no
# GPU, set *Runtime → Change runtime type → T4 GPU → Save*, wait for the reconnect, and run
# the cell again.

# %%
import subprocess

try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                          "--format=csv,noheader"], capture_output=True,
                         text=True, check=True).stdout.strip())
    DEVICE = "0"
except Exception:
    print("no GPU — this will work but will be very slow")
    DEVICE = "cpu"

print(f"\ndevice passed to dscript: {DEVICE}")

# %% [markdown]
# ## Step 2 — Install
#
# `dscript` pulls in torch and h5py. The pretrained weights are not bundled; they are
# fetched from Hugging Face the first time a model is named in Step 5.

# %%
!pip install -q dscript

# %% [markdown]
# ## Step 3 — Drive and paths
#
# Scores are written to Drive chunk by chunk. The embedding files are **not** kept — each
# chunk's `.h5` is deleted as soon as its pairs have been scored, which is the only reason
# this fits on a free Colab disk.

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

SCORE_PATH = f"{SCORE_DIR}/dscript_scores.csv"
MANIFEST_PATH = f"{SCORE_DIR}/dscript_scores.json"
WORK = "/content/dscript_work"
os.makedirs(WORK, exist_ok=True)

print(f"scores   : {SCORE_PATH}")
print(f"exists   : {os.path.exists(SCORE_PATH)}")
print(f"scratch  : {WORK}  (deleted between chunks, not on Drive)")

# %% [markdown]
# ## Step 4 — The pairs
#
# Both files come straight from the public repository, so there is nothing to upload. The
# subset carries only ids, label and split; the sequences are joined in from the full
# dataset.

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

missing = {p for p in set(sub.Protein1) | set(sub.Protein2) if p not in SEQ}
assert not missing, f"{len(missing)} proteins in the subset have no sequence, e.g. {list(missing)[:3]}"

proteins = sorted(set(sub.Protein1) | set(sub.Protein2))
print(f"\npairs    : {len(sub):,}")
print(f"proteins : {len(proteins):,}")
print(sub.groupby("Split").agg(pairs=("Label", "size"),
                               interacting=("Label", "mean")).to_string())

# %% [markdown]
# ## Step 5 — Load the model and check it is real
#
# Before spending hours embedding, confirm the downloaded weights behave like a trained
# interaction predictor and not like a broken or random one. Four checks:
#
# 1. The weights load into the architecture without a shape mismatch.
# 2. Scores come back as probabilities inside `[0, 1]`.
# 3. The scores are **not all the same** — a degenerate model that answers 0.5 to everything
#    would score exactly 0.5 AUROC and look like a bad result rather than a broken run.
# 4. The score barely moves when the two proteins are swapped. Interaction is symmetric, so
#    a model that gives wildly different answers to `(A, B)` and `(B, A)` is suspect.
#
# Check 4 is *measured and reported*, not asserted — D-SCRIPT's contact map is not
# symmetric by construction, so a small difference is expected and fine.

# %%
MODEL = "samsl/topsy_turvy_human_v1"   # the repository's recommended default

probe = proteins[:6]
with open(f"{WORK}/probe.fasta", "w") as f:
    for p in probe:
        f.write(f">{p}\n{SEQ[p][:1000]}\n")

probe_pairs = [(probe[0], probe[1]), (probe[1], probe[0]),
               (probe[2], probe[3]), (probe[3], probe[2]),
               (probe[4], probe[5]), (probe[5], probe[4])]
pd.DataFrame(probe_pairs).to_csv(f"{WORK}/probe.tsv", sep="\t",
                                 header=False, index=False)

!dscript embed --seqs {WORK}/probe.fasta --outfile {WORK}/probe.h5 -d {DEVICE}
!dscript predict --pairs {WORK}/probe.tsv --embeddings {WORK}/probe.h5 --model {MODEL} -o {WORK}/probe_out -d {DEVICE}

out = [p for p in os.listdir(WORK) if p.startswith("probe_out")]
print("\nfiles dscript predict wrote:", out)

probe_df = pd.read_csv(f"{WORK}/{out[0]}", sep="\t", header=None)
print("\nraw output, first rows:")
print(probe_df.head().to_string())

s = probe_df.iloc[:, -1].to_numpy(dtype=float)
checks = {
    "scores are in [0, 1]": bool(((s >= 0) & (s <= 1)).all()),
    "scores are not all identical": bool(s.std() > 1e-6),
    "one score per pair": len(s) == len(probe_pairs),
}
swap_gap = float(np.abs(s[0::2] - s[1::2]).max())

print()
for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
print(f"  [info] largest change when the pair is swapped: {swap_gap:.4f}")
assert all(checks.values()), "the model did not behave as expected — stop and read the output above"
print("\nmodel looks genuine, going on to the long step")

# %% [markdown]
# ## Step 6 — Score every pair, in chunks
#
# The loop is the whole trick. For each chunk of pairs it writes a FASTA holding only that
# chunk's proteins, embeds them, predicts, keeps the scores, then **deletes the `.h5`**.
# Peak disk is one chunk's embeddings rather than all of them.
#
# Proteins shared between chunks are embedded more than once. That costs time and saves
# about 130 GB of disk, which is the trade that makes this run at all.
#
# Sequences longer than `MAX_LEN` are cut. Only 0.9% of the subset is affected at 3,000,
# and the cap exists to stop one 34,350-residue protein from exhausting GPU memory. The
# count is recorded in the manifest.
#
# Progress is appended to Drive after every chunk, so a disconnect costs one chunk. Re-run
# the cell and it continues from where it stopped.

# %%
CHUNK_PAIRS = 500     # ~13 GB of embeddings per chunk
MAX_LEN = 3000

done = pd.read_csv(SCORE_PATH) if os.path.exists(SCORE_PATH) else pd.DataFrame(
    columns=["Protein1", "Protein2", "score"])
have = set(zip(done.Protein1, done.Protein2))
todo = sub[~sub.apply(lambda r: (r.Protein1, r.Protein2) in have, axis=1)]
print(f"already scored: {len(done):,} | still to do: {len(todo):,}")

n_chunks = int(np.ceil(len(todo) / CHUNK_PAIRS))
truncated = set()
t_start = time.time()

for c in range(n_chunks):
    part = todo.iloc[c * CHUNK_PAIRS:(c + 1) * CHUNK_PAIRS]
    names = sorted(set(part.Protein1) | set(part.Protein2))

    fa, pa, h5, res = (f"{WORK}/c.fasta", f"{WORK}/c.tsv",
                       f"{WORK}/c.h5", f"{WORK}/c_out")
    for f in (fa, pa, h5) + tuple(f"{WORK}/{x}" for x in os.listdir(WORK) if x.startswith("c_out")):
        if os.path.exists(f):
            os.remove(f)

    with open(fa, "w") as f:
        for p in names:
            seq = SEQ[p]
            if len(seq) > MAX_LEN:
                truncated.add(p)
                seq = seq[:MAX_LEN]
            f.write(f">{p}\n{seq}\n")
    part[["Protein1", "Protein2"]].to_csv(pa, sep="\t", header=False, index=False)

    t0 = time.time()
    !dscript embed --seqs {fa} --outfile {h5} -d {DEVICE} > /dev/null 2>&1
    !dscript predict --pairs {pa} --embeddings {h5} --model {MODEL} -o {res} -d {DEVICE} > /dev/null 2>&1

    wrote = [x for x in os.listdir(WORK) if x.startswith("c_out")]
    assert wrote, f"chunk {c}: dscript predict wrote nothing — run Step 5 again and read its output"
    got = pd.read_csv(f"{WORK}/{wrote[0]}", sep="\t", header=None)
    got = pd.DataFrame({"Protein1": got.iloc[:, 0], "Protein2": got.iloc[:, 1],
                        "score": got.iloc[:, -1].astype(float)})

    done = pd.concat([done, got], ignore_index=True)
    done.to_csv(SCORE_PATH, index=False)

    os.remove(h5)
    el = time.time() - t_start
    eta = el / (c + 1) * (n_chunks - c - 1)
    print(f"chunk {c + 1:>3}/{n_chunks} | {len(names):>4} proteins | "
          f"{time.time() - t0:>5.0f}s | total {len(done):>6,} | ETA {eta / 60:>5.1f} min")

print(f"\nfinished in {(time.time() - t_start) / 60:.1f} min")
print(f"sequences cut at {MAX_LEN:,}: {len(truncated)}")

# %% [markdown]
# ## Step 7 — Check the scores, and measure the training overlap
#
# Two separate things happen here.
#
# First the usual completeness checks: every pair scored exactly once, every score a
# probability, nothing missing.
#
# Then the honesty check. D-SCRIPT's human model was trained on human protein
# interactions, and this dataset is human too, so some of these proteins were very likely
# in its training data. The cell downloads D-SCRIPT's published human training pairs and
# reports how much of this subset it has seen before. **A high overlap does not make the
# result wrong — it makes it something other than a measurement of generalisation**, and
# the comparison table has to say so.

# %%
scores = pd.read_csv(SCORE_PATH)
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

TRAIN_URL = "https://raw.githubusercontent.com/samsledje/D-SCRIPT/main/data/pairs/human_train.tsv"
overlap = {"checked": False}
try:
    tr = pd.read_csv(TRAIN_URL, sep="\t", header=None, usecols=[0, 1],
                     names=["a", "b"])
    seen_prot = set(tr.a) | set(tr.b)
    seen_pair = {frozenset(x) for x in zip(tr.a, tr.b)}
    in_pair = sum(frozenset((a, b)) in seen_pair
                  for a, b in zip(sub.Protein1, sub.Protein2))
    overlap = {
        "checked": True,
        "train_pairs": len(tr),
        "subset_proteins_seen_in_training": sum(p in seen_prot for p in proteins),
        "subset_proteins_total": len(proteins),
        "subset_pairs_seen_in_training": int(in_pair),
    }
    print(f"\nD-SCRIPT human training set: {len(tr):,} pairs")
    print(f"  proteins of ours it has seen : "
          f"{overlap['subset_proteins_seen_in_training']:,} / {len(proteins):,} "
          f"({overlap['subset_proteins_seen_in_training'] / len(proteins):.1%})")
    print(f"  exact pairs of ours it saw   : {in_pair:,} / {len(sub):,} "
          f"({in_pair / len(sub):.1%})")
except Exception as e:
    print(f"\ncould not fetch the training pairs ({type(e).__name__}) — "
          "the overlap is unmeasured, say so in the comparison")

manifest = {
    "model": MODEL,
    "library": "dscript",
    "trained_by_us": False,
    "pretrained_on": "human PPI (D-SCRIPT / Topsy-Turvy release)",
    "pairs_scored": int(len(scores)),
    "proteins": len(proteins),
    "max_len": MAX_LEN,
    "sequences_truncated": len(truncated),
    "chunk_pairs": CHUNK_PAIRS,
    "subset_file": "comparison_subset.tsv",
    "swap_gap_probe": swap_gap,
    "training_overlap": overlap,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
with open(MANIFEST_PATH, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"\nsaved {SCORE_PATH}")
print(json.dumps(manifest, indent=2))
print("\nNow run 02_results.ipynb.")
