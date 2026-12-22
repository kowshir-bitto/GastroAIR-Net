
# Audit

Data-integrity audits for the paper *A Leakage-Aware Predictive Analytics Framework for Gastrointestinal Endoscopy Classification Using Adversarial Deep Learning*.

This folder contains the frozen data partition, the software requirements, the audit scripts, their outputs and the commands that reproduce them.

## Contents

| Path | Content |
|---|---|
| `splits/folds.csv` | Frozen five-fold split of GastroPath (columns: `relpath`, `cls`, `label`, `pseudo_group`, `fold`, `val_fold`), used unchanged by every model in the paper |
| `splits/split_report.json` | Split verification: 3,576 pseudo-groups, zero groups shared between folds, class balance per fold |
| `requirements.txt` | Package versions of the training environment (Python 3.12.3, CUDA 13.0) |
| `scripts/audit_overlap.py` | Pixel SHA-1, perceptual-hash and difference-hash overlap within one collection or between two |
| `scripts/embed_images.py` | DINOv2 ViT-S/14 (registers) embeddings, 224 px, L2-normalised |
| `scripts/audit_embedding_overlap.py` | Nearest-neighbour cosine distance within one collection or between two |
| `scripts/audit_residual_similarity.py` | Residual similarity between test and training images of every fold |
| `scripts/rescore_excluding.py` | Re-scores saved predictions with a list of images excluded |
| `results/` | Outputs reported in the paper |

## Data

| Dataset | Source | Folder used |
|---|---|---|
| GastroPath (4,598 images, 5 classes) | https://doi.org/10.6084/m9.figshare.33276858.v1 | `GastroPath images/` |
| GastroEndoNet (4,006 original images, 4 classes) | https://doi.org/10.17632/ffyn828yf4.3 | the original (non-augmented) images |
| GastroVision | https://github.com/DebeshJha/GastroVision | the nine folders mapped in Table 7 of the paper (3,383 images) |
| HyperKvasir (10,662 labelled images) | https://datasets.simula.no/hyper-kvasir/ | `labeled-images/` |

## Environment

```
python -m venv .venv
.venv/bin/pip install -r Codes/src/data/audit/requirements.txt
```

The audits run on a CPU; embedding all four collections takes one to two hours.

## Reproduction

Embeddings:

```
python Codes/src/data/audit/scripts/embed_images.py --root "data/GastroPath images" --out emb/gastropath
python Codes/src/data/audit/scripts/embed_images.py --root data/gastroendonet --out emb/gastroendonet
python Codes/src/data/audit/scripts/embed_images.py --root data/gastrovision --out emb/gastrovision
python Codes/src/data/audit/scripts/embed_images.py --root data/hyperkvasir --out emb/hyperkvasir
```

Overlap between GastroPath and GastroEndoNet (paper Section 3.3, Table 3):

```
python Codes/src/data/audit/scripts/audit_overlap.py --a "data/GastroPath images" --b data/gastroendonet --out results/gastropath_vs_gastroendonet
python Codes/src/data/audit/scripts/audit_embedding_overlap.py --a emb/gastropath --b emb/gastroendonet --out results/gastropath_vs_gastroendonet
python Codes/src/data/audit/scripts/audit_embedding_overlap.py --a emb/gastroendonet --out results/gastroendonet_within
python Codes/src/data/audit/scripts/audit_overlap.py --a "data/GastroPath images" --out results/gastropath_within_hash
```

Residual similarity across the frozen folds (paper Section 4.4):

```
python Codes/src/data/audit/scripts/audit_residual_similarity.py --emb emb/gastropath --folds Codes/src/data/audit/splits/folds.csv --out results/residual_similarity
```

Overlap between GastroVision and HyperKvasir, and within GastroVision (paper Section 4.8.5, Table 6):

```
python Codes/src/data/audit/scripts/audit_overlap.py --a data/gastrovision --b data/hyperkvasir --out results/gastrovision_vs_hyperkvasir
python Codes/src/data/audit/scripts/audit_embedding_overlap.py --a emb/gastrovision --b emb/hyperkvasir --out results/gastrovision_vs_hyperkvasir
python Codes/src/data/audit/scripts/audit_overlap.py --a data/gastrovision --out results/gastrovision_within
python Codes/src/data/audit/scripts/audit_embedding_overlap.py --a emb/gastrovision --out results/gastrovision_within
```

Zero-shot evaluation without the GastroVision images that also occur in HyperKvasir, from the saved predictions of each run:

```
python Codes/src/data/audit/scripts/rescore_excluding.py --runs Outputs/runs --dataset gastrovision --flags Codes/src/data/audit/results/gastrovision_vs_hyperkvasir/shared_images.csv --out results/rescored_gastrovision.csv
```

## Thresholds

| Fingerprint | Threshold | Meaning |
|---|---|---|
| Pixel SHA-1 | equal | identical decoded pixels |
| pHash and dHash (64-bit, after cropping to the field of view) | both ≤ 2 | near-exact copy |
| DINOv2 cosine distance | ≤ 0.12 | same image, reprocessed (calibrated visually) |
| DINOv2 cosine distance | 0.12 to 0.15 | probable copy or another frame of the same scene |
| DINOv2 cosine distance | ≤ 0.15 | pseudo-group radius used for the split |

The `hash_pairs.csv` files also list looser hash candidates (pHash ≤ 8, dHash ≤ 12, thumbnail correlation ≥ 0.90); these were reviewed and are not counted as copies.

## Results

| Audit | Result | File |
|---|---|---|
| GastroPath, within | 0 exact and 0 near-exact duplicates | `results/gastropath_within_hash/` |
| GastroPath vs GastroEndoNet | 0 pixel-identical, 39 near-exact by hash; by embedding 3,084 reprocessed copies, 301 probable copies, 1,213 without a counterpart (381 of them cancer) | `results/gastropath_vs_gastroendonet/` |
| GastroEndoNet, within | 74 images within cosine distance 0.02 of another image | `results/gastroendonet_within/` |
| Frozen folds | 3,576 pseudo-groups, none split across folds | `splits/split_report.json` |
| Residual similarity | group-aware split: 0 test images within 0.05 and 109 (2.4%) within 0.10 of a training image; random split: 0.8% and 10.8% | `results/residual_similarity/` |
| GastroVision vs HyperKvasir | 0 pixel-identical; 22 GastroVision images (0.65%) also in HyperKvasir, 19 as the same image and 3 as the same scene, after visual review of all 43 candidates | `results/gastrovision_vs_hyperkvasir/` |
| GastroVision, within | 8 duplicate pairs (1 pixel-identical, 7 near-exact), one with conflicting labels | `results/gastrovision_within/` |
