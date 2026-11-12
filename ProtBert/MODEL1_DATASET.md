# Dataset — `merged_interactions.tsv`

Reference documentation for the dataset behind **Model 1** (`ProtBert_PPI_Colab.ipynb`).

Every number in this file was measured directly from `merged_interactions.tsv` with pandas,
not copied from the notebook prose. Where a figure comes from somewhere else it is labelled.

---

## 1. File at a glance

| Property | Value |
|---|---|
| File | `merged_interactions.tsv` |
| Format | Tab-separated, one header row |
| Rows | 50,000 protein pairs |
| Columns | 5 |
| Unique proteins | 18,179 |
| Total residues | 10,520,427 |
| Missing values | 0 (all five columns complete) |
| Task | Binary classification — does this protein pair interact? |

### Schema

| Column | Type | Description |
|---|---|---|
| `Protein1` | str | UniProt accession of the first protein (e.g. `O43678`) |
| `Protein2` | str | UniProt accession of the second protein |
| `Sequence1` | str | Full amino-acid sequence of `Protein1`, single-letter code |
| `Sequence2` | str | Full amino-acid sequence of `Protein2` |
| `Label` | int64 | `1` = interacting pair, `0` = non-interacting pair |

The sequences are denormalised — a protein appearing in 109 pairs has its full sequence
repeated 109 times in the file. Model 1 exploits this: Cell 6 deduplicates to 18,179 unique
proteins before embedding, which is a **5.5× saving** over embedding all 100,000 pair-slots.

---

## 2. Integrity checks

All of these were run and all passed:

| Check | Result |
|---|---|
| Exact duplicate rows | 0 |
| Duplicate pairs ignoring order — `(A,B)` vs `(B,A)` | 0 |
| Self-pairs — `Protein1 == Protein2` | 0 |
| Null / missing cells | 0 |
| Protein IDs mapping to more than one sequence | 0 — the ID→sequence map is 1:1 and consistent |

That last one matters: it is what makes the "embed each protein once, reuse everywhere"
strategy in Cell 6 valid. If one accession carried two different sequences, the cached
embedding would be wrong for some of its pairs.

---

## 3. Class balance

| Label | Pairs | Share |
|---|---|---|
| `1` — interacting | 25,000 | 50.0% |
| `0` — non-interacting | 25,000 | 50.0% |

Exactly balanced. Two consequences worth carrying into evaluation:

- **Accuracy is not meaningless here** (unlike most PPI datasets, which are heavily negative-
  skewed), but it is still less informative than AUROC/AUPRC because it depends on threshold.
- **The AUPRC chance floor is ~0.50**, so an AUPRC of 0.75 means "1.5× better than random",
  not "very good". This is why Cell 12b draws the chance line at each split's own positive
  rate rather than a hardcoded 0.5 — the three splits land at 0.5009 / 0.4987 / 0.4984, close
  but not identical.

---

## 4. Sequence length distribution

Measured over the 18,179 **unique** proteins (not per pair-slot, which would over-weight hubs).

| Statistic | Residues |
|---|---|
| Mean | 578.7 |
| Std dev | 618.2 |
| Min | 2 |
| 5th percentile | 117 |
| 25th percentile | 269 |
| **Median** | **430** |
| 75th percentile | 693 |
| 88th percentile | 1,018 |
| 95th percentile | 1,493 |
| 99th percentile | 2,791 |
| Max | 34,350 |

Heavily right-skewed — the mean sits well above the median and the longest protein is
34,350 residues (titin-scale).

### Why this drives `MAX_LEN = 1024`

| Truncation limit | Proteins kept whole |
|---|---|
| 512 residues | 60.08% |
| **1,024 residues** | **88.17%** |

Model 1 truncates at 1,024 residues. That keeps ~88% of proteins fully intact; the remaining
~12% lose their C-terminal tail. Since the pooled representation is a **mean over residues**,
truncation biases those proteins' embeddings toward N-terminal domains. Worth remembering
before concluding the model is weak on long proteins — part of that is a truncation artefact,
not a modelling failure.

Two extremes to be aware of: the shortest sequence is **2 residues**, which cannot carry
meaningful structure and whose mean-pooled embedding is close to noise.

### Alphabet

21 distinct characters: the 20 standard amino acids plus **`U` (selenocysteine), 36
occurrences**. No `B`, `Z`, `O`, or `X` present.

Cell 6's `prepare()` maps `U`, `Z`, `O`, `B` → `X` before tokenising, because ProtBert's
vocabulary has no token for them. Only the 36 `U` residues are actually affected here, so the
rewrite is essentially a no-op on this dataset — but it is the correct guard to keep.

---

## 5. Protein participation — the leakage structure

This section is the most important one in this document. It is what motivates the entire
C1/C2/C3 split design and the baseline checks in Model 1.

### Which proteins appear in which class

| Group | Proteins | Share of 18,179 |
|---|---|---|
| Appears in ≥1 **positive** pair | 11,037 | 60.7% |
| Appears in ≥1 **negative** pair | 17,147 | 94.3% |
| Appears in **both** | 10,005 | 55.0% |
| **Appears ONLY in negative pairs** | **7,142** | **39.3%** |
| Appears ONLY in positive pairs | 1,032 | 5.7% |

**39.3% of all proteins are never once seen in a positive pair.** For those 7,142 proteins,
protein identity alone is a near-perfect predictor of the label — a model that memorises
"this accession only ever appears in negatives" is right every time it sees one, without
learning any biology.

This is the signature of **randomly sampled negatives**: the negative set was almost certainly
built by drawing protein pairs at random rather than from experimentally verified
non-interactions. Random sampling pulls in a long tail of proteins that appear nowhere else.

### Degree distribution

Degree = number of pairs a protein appears in, counting both columns.

| Statistic | Value |
|---|---|
| Mean | 5.50 |
| Median | 4 |
| 75th percentile | 7 |
| 90th percentile | 11 |
| 99th percentile | 26 |
| Max | 109 |
| Proteins appearing exactly once | 2,060 (11.3%) |

Top hubs: `Q9H4M7` (109), `Q92731` (101), `Q69YN4` (100), `P01106` (91, MYC), `Q14258` (85),
`P03372` (85, ESR1), `P05067` (79, APP), `P04637` (70, TP53).

### Degree correlates with class — the confound

| Group | Mean degree |
|---|---|
| Proteins appearing in positive pairs | 7.25 |
| Proteins appearing **only** in negative pairs | 2.80 |

A protein's degree carries **2.6× signal** about its class before any sequence is read. High
degree → likely in positive pairs; low degree → likely negative-only. Any model evaluated on
a random split can ride this shortcut.

### Sequence length also correlates with class (mildly)

| Pairs | Mean residues per protein-slot |
|---|---|
| Positive pairs | 638.5 |
| Negative pairs | 584.6 |

A ~9% difference. Small, but non-zero — which is exactly why Model 1 runs a length-only
baseline. Measured, that baseline reaches AUROC 0.5233 / 0.5447 / 0.5570 on C1/C2/C3: real
but weak, so length is not driving the results.

---

## 6. The C1 / C2 / C3 splits

Model 1 does **not** split randomly over pairs. Cell 8 holds out 25% of *proteins*
(4,544 of 18,179, seeded `np.random.default_rng(42)`) and then classifies every pair by how
many of its two proteins fall in that held-out set.

| Split | Definition | Pairs | Positive rate | What it measures |
|---|---|---|---|---|
| train | both proteins seen | 22,560 | 0.5010 | — |
| val | both proteins seen | 2,820 | 0.5011 | early-stopping signal |
| **C1** | both proteins seen | 2,821 | 0.5009 | optimistic; the number a naive random split would report |
| **C2** | exactly one protein unseen | 18,667 | 0.4987 | generalisation to a new partner |
| **C3** | both proteins unseen | 3,132 | 0.4984 | genuine generalisation to novel proteins |

Reproduced exactly — these counts match the notebook's split cell with seed 42.

Note the sizes are uneven by construction: holding out 25% of proteins means ~44% of *pairs*
have exactly one held-out protein, so C2 is by far the largest test split while C1 and C3 are
each under 3,200 pairs. **C3 at n=3,132 is the split that matters most and has the least
statistical power** — differences of ~0.01 AUROC on C3 are within noise.

---

## 7. How much of the benchmark is leakage? (measured)

The two trivial baselines from Cell 11, computed directly on this dataset. Neither one sees a
single amino acid — they use only length, or only training-set degree.

| Baseline | C1 AUROC | C2 AUROC | C3 AUROC |
|---|---|---|---|
| Length-only | 0.5233 | 0.5447 | 0.5570 |
| **Degree / frequency** | **0.8230** | 0.6430 | **0.5000** |
| ProtBert + MLP *(v1 run, from the notebook)* | 0.7940 | 0.7639 | 0.7494 |

Read the degree row carefully. Three findings:

1. **On C1, the degree baseline (0.8230) beats ProtBert (0.7940).** A model that knows nothing
   but how often each protein appeared in training outperforms a 420M-parameter protein
   language model. Any C1-style random-split number from this dataset is largely measuring
   memorised graph topology, not interaction biology.
2. **On C3, the degree baseline collapses to exactly 0.5000** — precisely chance. Unseen
   proteins have zero training degree, so the shortcut is fully unavailable. This is the
   confirmation that the C3 split is doing its job.
3. **ProtBert holds up on C3 (0.7494) where the shortcut is gone.** The model is learning
   something real from sequence — roughly 0.75 AUROC of it. That, not the C1 number, is the
   honest headline.

The gap between C1 (0.7940) and C3 (0.7494) looks small for ProtBert, but the baselines show
the two numbers are made of completely different material.

---

## 8. Known limitations of this dataset

1. **Negatives are almost certainly randomly sampled, not experimentally verified.** The
   evidence: 7,142 proteins appear only in negatives, the degree/class correlation is 2.6×,
   and the degree baseline hits 0.82 on a random split. Real non-interaction is expensive to
   establish, so this is the norm in public PPI sets — but it caps how much the numbers can
   be trusted.
2. **Some "negatives" are likely false.** Randomly drawn pairs include genuine interactions
   that simply have not been reported yet. This puts a ceiling on achievable AUPRC that no
   model can cross.
3. **No provenance metadata.** The file carries no source database, detection method,
   confidence score, or publication for any pair, so there is no way to filter to
   high-confidence interactions or to weight by evidence quality.
4. **No species column.** The accessions look human (MYC, TP53, APP, ESR1 among the hubs) but
   this is not verifiable from the file. Cross-species contamination cannot be ruled out.
5. **Hub bias.** The top protein appears in 109 pairs while 2,060 proteins appear once. Any
   pair-level metric is weighted toward well-studied proteins, which are themselves an
   unrepresentative slice of the proteome (study bias, not biology).
6. **No structural or interface information.** Sequence only — nothing about binding sites,
   domains, or complexes.
7. **Length truncation at 1,024 residues affects 11.8% of proteins**, biasing their
   embeddings toward N-terminal regions.

---

## 9. Reproducing the numbers in this file

```python
import pandas as pd, numpy as np

df = pd.read_csv("merged_interactions.tsv", sep="\t")

# section 1-3
print(df.shape, df.Label.value_counts().to_dict())
ids  = pd.concat([df.Protein1, df.Protein2])
seqs = pd.concat([df.Sequence1, df.Sequence2])
proteins = pd.DataFrame({"id": ids.values, "seq": seqs.values}).drop_duplicates("id")
print("unique proteins:", len(proteins))

# section 4
L = proteins.seq.str.len()
print(L.describe(percentiles=[.05, .25, .5, .75, .88, .95, .99]))
print("frac <= 1024:", (L <= 1024).mean())

# section 5 — the leakage structure
pos = set(pd.concat([df[df.Label == 1].Protein1, df[df.Label == 1].Protein2]))
neg = set(pd.concat([df[df.Label == 0].Protein1, df[df.Label == 0].Protein2]))
print("only-negative proteins:", len(neg - pos))
deg = ids.value_counts()
print("mean degree, positive proteins:", deg.reindex(list(pos)).mean())
```

Sections 6 and 7 are reproduced by running Cells 8 and 11 of `ProtBert_PPI_Colab.ipynb`, or
the standalone Cell 12b overlay which refits the degree baseline itself.

---

*Companion document: `MODEL1_DOCUMENTATION.md` — the Model 1 pipeline and the AUROC/AUPRC
curve work.*
