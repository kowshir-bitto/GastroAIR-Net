# GastroAIR-Net: leakage-aware GI endoscopy classification

Code for *A Leakage-Aware Predictive Analytics Framework for Gastrointestinal
Endoscopy Classification Using Adversarial Deep Learning*.

---

## 1. Data

### 1.1 GastroPath: the main dataset (public)

4,598 de-identified JPEG frames, 512 × 512, in five classes, one folder per class:

```
GastroPath Dataset/
├── Cancer/          393
├── Gerd/            962
├── Gerd Normal/    1108
├── Polyp/           912
└── Polyp Normal/   1223
```

The images come from routine endoscopy at Zainul Haque Sikder Women's Medical
College and Hospital, Dhaka. Gastroenterologists of the hospital confirmed the
labels, and cancer was confirmed by histopathology.

- **Download:** <https://doi.org/10.6084/m9.figshare.33276858.v1>
- The ethics approval, the consent form and the hospital access request are
  deposited with the dataset.
- The four non-cancer classes extend the earlier GastroEndoNet collection from
  the same hospital. The provenance audit in §4 maps every image to its
  GastroEndoNet counterpart.

The pipeline runs unchanged on any dataset that has this folder layout and uses
`contracts.CLASS_NAMES` as its folder names.

### 1.2 GastroVision: the cross-dataset test set (public)

- **Official source:** <https://github.com/DebeshJha/GastroVision>. The request
  form is linked from that repository, and it is the source to cite.
- **Mirror actually used**, because the official host is not reachable from
  every network:

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download('prabhashj07/Gastrovision', repo_type='dataset',
                  local_dir='Data/external/gastrovision', max_workers=4)
EOF
```

GastroVision has 8,000 images in 27 classes from two centres: Bærum, Norway and
Karolinska, Sweden. 3,383 of them map onto the five GastroPath classes.

**Two caveats travel with every GastroVision number:**

- **Partial overlap with the pretraining data.** The Bærum centre also supplied
  HyperKvasir (§1.3), which provides the DAP checkpoint.
  - The image-level audit in `Codes/src/data/audit` found 22 of the 3,383 mapped
    images (0.65%) in labelled HyperKvasir.
  - At most 7 of the 677 fine-tuning test images (1.0%) are affected.
  - Read GastroVision results as cross-dataset transfer, not as evaluation on an
    unseen centre. Treat margins smaller than 0.65 percentage points as ties.
- **Site-restricted cancer.** The GastroVision cancer class is mapped from
  colorectal cancer only. GastroPath's Cancer class is not restricted to the
  colon.

### 1.3 HyperKvasir: pretraining source only (public)

**Not an evaluation dataset.** It supplies the domain-adaptive pretraining
checkpoint that the proposed model loads, so `dap` and `dap_air` cannot be
reproduced without it.

- **Official source:** <https://datasets.simula.no/hyper-kvasir/>
- Mirror used:

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download('sahilur/hyper-kvasir-labeled-images', repo_type='dataset',
                  local_dir='Data/external/hyperkvasir', max_workers=2)
EOF
unzip -q 'Data/external/hyperkvasir/*.zip' -d Data/external/hyperkvasir/extracted
```

If `Outputs/dap/swin_tiny_hyperkvasir.pt` is already present, you do **not** need
these images, because the checkpoint is what the model loads. You need them only
to re-run `dap_pretrain.py` from scratch.

> HuggingFace rate-limits unauthenticated downloads. Set `HF_TOKEN`, or expect
> HTTP 429 and retry.

---

## 2. Environment

Built and tested on aarch64 with an NVIDIA GB10 (Blackwell, sm_121) and CUDA 13.0.

```bash
python -m venv ~/venvs/gastro
~/venvs/gastro/bin/pip install --upgrade pip
~/venvs/gastro/bin/pip install torch==2.13.0+cu130 torchvision \
    --index-url https://download.pytorch.org/whl/cu130
~/venvs/gastro/bin/pip install timm albumentations opencv-python-headless einops \
    scikit-learn pandas matplotlib seaborn scipy statsmodels umap-learn \
    grad-cam shap lime openpyxl xlsxwriter pyyaml tqdm huggingface_hub thop
```

On other platforms, drop `--index-url` and let pip pick the CUDA build. The exact
versions used for the paper are pinned in
[Codes/src/data/audit/requirements.txt](Codes/src/data/audit/requirements.txt).

Every command below assumes:

```bash
export PY=~/venvs/gastro/bin/python
```

---

## 3. Reproducing

Run the stages in order. Every stage can be resumed: `RunWriter` refuses to
overwrite a finished run, so re-running skips work that is already done.

### Stage 1: preprocessing and the frozen splits

```bash
$PY Codes/preprocess/build_manifest.py --root "GastroPath Dataset" --out Data/interim
$PY Codes/preprocess/build_pseudo_groups.py --root "GastroPath Dataset" \
      --manifest Data/interim/manifest.csv --out Data/interim --threshold 0.15
$PY Codes/preprocess/inspect_clusters.py --root "GastroPath Dataset" \
      --manifest Data/interim/manifest.csv --emb Data/interim/dinov2_embeddings.npy \
      --out Outputs/figures/data --thresholds 0.10 0.15
$PY Codes/preprocess/apply_clahe.py --src "GastroPath Dataset" \
      --dst Data/processed/clahe --no-white-balance
$PY Codes/preprocess/confound_probe.py --manifest Data/interim/manifest.csv \
      --roots "GastroPath Dataset=raw" "Data/processed/clahe=clahe" \
      --out Outputs/tables
$PY Codes/scripts/build_splits.py
```

The frozen split used in the paper (3,576 pseudo-groups, five group-aware
stratified folds, seed 42) is in
[Codes/src/data/audit/splits/folds.csv](Codes/src/data/audit/splits/folds.csv).
`build_splits.py` refuses to overwrite an existing `folds.csv` without `--force`.
**Every paired statistical test in the paper depends on those folds being
byte-identical across all models.** Use the released file and do not regenerate
it.

CLAHE is produced only as an ablation input. The probe shows that it *raises*
the acquisition confound (0.5137 → 0.5448), so it is not in the main path.

### Stage 2: baselines and the proposed model

```bash
bash Codes/scripts/run_baselines.sh              # 5 baselines x 5 folds
$PY  Codes/scripts/dap_pretrain.py --epochs 30   # HyperKvasir trunk -> Outputs/dap/
bash Codes/scripts/run_gastroair.sh              # dap, air, cdc, dap_air x 5 folds
```

All 45 internal runs take roughly 8 h on one GB10. **They run sequentially by
design.** The GPU is shared on our machine, and concurrent runs corrupt the
latency figures.

### Stage 3: cross-dataset evaluation on GastroVision

```bash
$PY Codes/scripts/build_external_manifests.py

# proposed model, both protocols
$PY Codes/scripts/eval_external.py --dataset gastrovision --protocol zeroshot \
      --variant dap_air --all-folds
$PY Codes/scripts/eval_external.py --dataset gastrovision --protocol finetune \
      --epochs 50 --variant dap_air --all-folds

# every baseline under the same protocols, for the head-to-head comparison
bash Codes/scripts/run_external_baselines.sh all

$PY Codes/scripts/align_zeroshot_to_finetune.py
```

`align_zeroshot_to_finetune.py` re-scores zero-shot on the fine-tune test split.
Without it, the reported adaptation gain is inflated.

This stage takes about 6 h. Zero-shot takes minutes; most of the time goes to
the 30 fine-tune runs.

### Stage 4: efficiency re-measurement

```bash
# stop other GPU work first, then:
$PY Codes/scripts/remeasure_efficiency.py --trials 5
```

**Do not skip this if you intend to quote latency.** The per-run
`efficiency.json` values are unusable. Each model was timed once inside its own
training job, hours apart, on a shared GPU, and variants with *identical*
GFLOPs spanned 1.47×.

This script re-times every variant in one process. It interleaves them
round-robin, rotates the order in each trial, and reports the spread between
trials as the error bar. The variants that share the same GFLOPs should come out
at ≈1.00×. If they do not, the device was not quiet, and the script says so.

### Stage 5: analysis, tables and figures

```bash
$PY Codes/src/analysis/significance.py --reference swin_tiny
$PY Codes/src/analysis/external_stats.py --datasets gastrovision
$PY Codes/src/viz/ablation_figures.py            # T5, R5, R6
$PY Codes/src/viz/curve_figures.py               # R1, R2, R3, R10, T9
$PY Codes/src/viz/analysis_figures.py            # T8, R9, R8, R11, R12
$PY Codes/src/viz/confusion.py --variants swin_tiny dap_air   # R4
$PY Codes/src/viz/curves.py                      # training dynamics
$PY Codes/src/viz/data_model_figures.py          # D1, D4, D5, D6, M1, M3, M4, M5
$PY Codes/src/viz/xai.py --variant dap_air --fold 0                     # R7
$PY Codes/src/viz/xai_external.py --dataset gastrovision --per-class 6  # R7b, R7c, T11
$PY Codes/scripts/build_tables.py                # T3, T4, T6
$PY Codes/scripts/build_t1_t2_and_sidecars.py    # T1, T2, figure sidecars
$PY Codes/scripts/build_t10_sota.py              # T10
$PY Codes/scripts/build_t13_complexity.py        # T13 complexity
$PY Codes/scripts/build_t14_external_headtohead.py  # T14 external head-to-head
$PY Codes/scripts/build_excel.py                 # 15-sheet workbook
$PY Codes/scripts/check_deliverables.py          # coverage audit -> FIGURES_INDEX.md
```

### Stage 6: verify the wiring

```bash
$PY Codes/scripts/integration_test.py
```

The test runs 10 checks:

- every model returns the contract dict;
- the ablation flags actually switch;
- **the AIR branch is absent from the `eval()` graph**, which is the
  zero-inference-cost claim;
- the losses share one signature;
- the cost matrix is asymmetric in the right direction;
- the dataloaders do not augment validation or test data;
- run directories are immutable;
- a real 2-epoch run produces all ten required artifacts.

Disposable runs are deleted afterwards.

---

## 4. Data audits

[Codes/src/data/audit](Codes/src/data/audit) holds the scripts, the frozen folds
and the outputs of every audit reported in the paper. Its own README says how to
run them. It covers four audits:

- **GastroPath vs GastroEndoNet provenance.** Every GastroPath image is matched
  to its GastroEndoNet original by pixel, perceptual-hash and DINOv2
  fingerprints.
- **Near-duplicates within each dataset.**
- **GastroVision vs HyperKvasir overlap**, with the list of shared images.
- **Residual similarity across the frozen folds.** This measures how close each
  test image is to its nearest training image.

---

## 5. Utility scripts

| Script | Purpose |
|---|---|
| `scripts/purge.py` | Permanently removes a variant or dataset and its registry rows. Run it with `--dry-run` first. It refuses to run while a training job could append to the registry, and it protects the DAP checkpoint. |
| `scripts/remeasure_efficiency.py` | Interleaved latency and throughput re-measurement (Stage 4). |
| `scripts/check_deliverables.py` | Coverage audit. Writes `Outputs/FIGURES_INDEX.md` and names anything missing or stub-sized. |
| `scripts/integration_test.py` | End-to-end wiring test (Stage 6). |

---

## 6. How the code is organised

```
Codes/
├── src/
│   ├── contracts.py          the interface contract; read this first
│   ├── data/                 splits, dataset, transforms, external loader, audit/
│   ├── models/               baselines.py + gastroair.py (the proposed model)
│   ├── losses/               factory.py + cdc.py
│   ├── engine/               trainer and the run-artifact writer
│   ├── analysis/             metrics, significance, tables, Excel
│   └── viz/                  every figure
├── preprocess/               manifest, pseudo-groups, CLAHE, confound probe
├── configs/                  one YAML per experiment, frozen into each run
└── scripts/                  CLI entrypoints
```

`contracts.py` fixes every constant, path, column name and call signature. The
modules were written against it independently. **Change a value in
`contracts.py` first, never locally in a module.**

The model factory has the five baselines plus `gastroair`. Every rung of the
ablation ladder (`dap`, `air`, `cdc`, `dap_air`) is the *same class* under
different `cfg.extra` flags. That is why `run_id` must carry the variant:
without it, two ablation rows would collide in one directory.

### The run-artifact contract

Every run writes an **immutable** directory,
`Outputs/runs/{model}__{variant}__{dataset}__f{fold}__s{seed}/`, containing these
files:

- `probs.npy`, `labels.npy`, `features.npy`, `sample_ids.csv`
- `history.csv`, `metrics.json`, `efficiency.json`
- `checkpoint.pt`, `config.yaml`, `env.json`

It also appends one row to `Outputs/registry.csv`.

Every table and figure is regenerated from those files. No figure loads a
model, and no script recomputes a metric that `analysis/metrics.py` already
defines. This is what makes the whole result set reproducible from
`Outputs/runs/` alone, and it is why an existing run directory is refused
rather than overwritten.
