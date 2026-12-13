# GastroAIR-Net — leakage-controlled GI endoscopy classification

Code for *Acquisition-Invariant Learning under Leakage-Controlled Evaluation for
Multi-Class Gastrointestinal Endoscopy Classification*.

**This repository holds code only.** Datasets, checkpoints, run artifacts, tables
and figures are excluded by [.gitignore](.gitignore) — about 9 GB of them. See
*Data* for how to obtain the inputs and *Reproducing* for how to regenerate
everything else.

---

## 1. Data

### 1.1 GastroPath — the main dataset (private)

4,598 JPEG frames, 512 × 512, five classes, one folder per class:

```
GastroPath Dataset/
├── Cancer/          393
├── Gerd/            962
├── Gerd Normal/    1108
├── Polyp/           912
└── Polyp Normal/   1223
```

Clinician-labelled and **not publicly redistributable**. Requests go to the
corresponding author. Any dataset with this folder layout and
`contracts.CLASS_NAMES` as folder names runs through the pipeline unchanged.

### 1.2 GastroVision — the external test set (public)

The only external dataset in this work.

- **Official source:** <https://github.com/DebeshJha/GastroVision>
  (request form linked from the repository; this is the citable source)
- **Mirror actually used**, because the official host is not reachable from every
  network:

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download('prabhashj07/Gastrovision', repo_type='dataset',
                  local_dir='Data/external/gastrovision', max_workers=4)
EOF
```

8,000 images, 27 classes, two centres (Bærum, Norway and Karolinska, Sweden).
3,383 map onto the five GastroPath classes.

**Two caveats that must travel with any GastroVision number:**

- **Cleaner, not unseen.** The Bærum centre is also the source of HyperKvasir
  (§1.3), which supplies the DAP checkpoint. No image-level overlap check has
  been run. Read "external" as *not a dataset known to contain the pretraining
  images*, not as *unseen centre*.
- **Site-restricted cancer.** The Cancer class is mapped from colorectal cancer
  only, whereas GastroPath's Cancer class is not restricted to the colon.

### 1.3 HyperKvasir — pretraining source only (public)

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

If `Outputs/dap/swin_tiny_hyperkvasir.pt` is already present you do **not** need
these images — the checkpoint is what the model loads. You only need them to
re-run `dap_pretrain.py` from scratch.

> HuggingFace rate-limits unauthenticated downloads. Set `HF_TOKEN` or expect
> HTTP 429 and retry.

---

## 2. Environment

Built and tested on aarch64 with an NVIDIA GB10 (Blackwell, sm_121), CUDA 13.0.

```bash
python -m venv ~/venvs/gastro
~/venvs/gastro/bin/pip install --upgrade pip
~/venvs/gastro/bin/pip install torch==2.13.0+cu130 torchvision \
    --index-url https://download.pytorch.org/whl/cu130
~/venvs/gastro/bin/pip install timm albumentations opencv-python-headless einops \
    scikit-learn pandas matplotlib seaborn scipy statsmodels umap-learn \
    grad-cam shap lime openpyxl xlsxwriter pyyaml tqdm huggingface_hub thop
```

On other platforms drop `--index-url` and let pip pick the CUDA build.

Every command below assumes:

```bash
export PY=~/venvs/gastro/bin/python
```

---

## 3. Reproducing

Run in order. Every stage is resumable — `RunWriter` refuses to overwrite a
finished run, so re-running skips completed work.

### Stage 1 — preprocessing and the frozen splits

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

`build_splits.py` refuses to overwrite an existing `folds.csv` without `--force`.
**Every paired statistical test in the paper depends on those folds being
byte-identical across all models.** Do not regenerate them.

CLAHE is produced as an ablation input only. The probe shows it *raises* the
acquisition confound (0.5137 → 0.5448), so it is not in the main path.

### Stage 2 — baselines and the proposed model

```bash
bash Codes/scripts/run_baselines.sh              # 5 baselines x 5 folds
$PY  Codes/scripts/dap_pretrain.py --epochs 30   # HyperKvasir trunk -> Outputs/dap/
bash Codes/scripts/run_gastroair.sh              # dap, air, cdc, dap_air x 5 folds
```

Roughly 8 h on one GB10 for all 45 internal runs. **Sequential by design** — the
GPU is shared on our machine, and concurrent runs corrupt the latency figures.

### Stage 3 — external evaluation on GastroVision

```bash
$PY Codes/scripts/build_external_manifests.py

# proposed model, both protocols
$PY Codes/scripts/eval_external.py --dataset gastrovision --protocol zeroshot \
      --variant dap_air --all-folds
$PY Codes/scripts/eval_external.py --dataset gastrovision --protocol finetune \
      --epochs 50 --variant dap_air --all-folds

# every baseline, same protocols - this is what makes the head-to-head possible
bash Codes/scripts/run_external_baselines.sh all

$PY Codes/scripts/align_zeroshot_to_finetune.py
```

`align_zeroshot_to_finetune.py` re-scores zero-shot on the fine-tune test split.
Without it the reported adaptation gain is inflated: +0.2954 naive against
**+0.2710** aligned.

~6 h: zero-shot is minutes, the 30 fine-tune runs are the cost.

### Stage 4 — efficiency re-measurement

```bash
# stop other GPU work first, then:
$PY Codes/scripts/remeasure_efficiency.py --trials 5
```

**Do not skip this if you intend to quote latency.** The per-run
`efficiency.json` values are unusable: each model was timed once inside its own
training job, hours apart, on a shared GPU, and variants with *identical* GFLOPs
spanned 1.47×. This script re-times every variant in one process, interleaved
round-robin with the order rotated per trial, and reports the between-trial
spread as the error bar. The same-GFLOPs family should come out at ≈1.00×; if it
does not, the device was not quiet and the script says so.

### Stage 5 — analysis, tables and figures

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

### Stage 6 — verify the wiring

```bash
$PY Codes/scripts/integration_test.py
```

10 checks: every model returns the contract dict, the ablation flags actually
switch, **the AIR branch is absent from the `eval()` graph** (the
zero-inference-cost claim), losses share one signature, the cost matrix is
asymmetric in the right direction, dataloaders do not augment val/test, run
directories are immutable, and a real 2-epoch run produces all ten required
artifacts. Disposable runs are deleted afterwards.

---

## 4. Utility scripts

| Script | Purpose |
|---|---|
| `scripts/purge.py` | Permanently remove a variant or dataset and its registry rows. `--dry-run` first; it refuses to run while a training job could append to the registry, and it protects the DAP checkpoint. |
| `scripts/remeasure_efficiency.py` | Interleaved latency and throughput re-measurement (Stage 4). |
| `scripts/check_deliverables.py` | Coverage audit. Writes `Outputs/FIGURES_INDEX.md` and names anything missing or stub-sized. |
| `scripts/integration_test.py` | End-to-end wiring test (Stage 6). |

---

## 5. How the code is organised

```
Codes/
├── src/
│   ├── contracts.py          the interface contract — read this first
│   ├── data/                 splits, dataset, transforms, external loader
│   ├── models/               baselines.py + gastroair.py (the proposed model)
│   ├── losses/               factory.py + cdc.py
│   ├── engine/               trainer and the run-artifact writer
│   ├── analysis/             metrics, significance, tables, Excel
│   └── viz/                  every figure
├── preprocess/               manifest, pseudo-groups, CLAHE, confound probe
├── configs/                  one YAML per experiment, frozen into each run
└── scripts/                  CLI entrypoints
```

`contracts.py` fixes every constant, path, column name and call signature.
Modules were written against it independently. **Change it there first, never
locally.**

Model names in the factory: five baselines plus `gastroair`. Every rung of the
ablation ladder (`dap`, `air`, `cdc`, `dap_air`) is the *same class* under
different `cfg.extra` flags — which is why `run_id` must carry the variant, or
two ablation rows would collide on one directory.

### The run-artifact contract

Every run writes an **immutable**
`Outputs/runs/{model}__{variant}__{dataset}__f{fold}__s{seed}/` containing
`probs.npy` `labels.npy` `features.npy` `sample_ids.csv` `history.csv`
`metrics.json` `efficiency.json` `checkpoint.pt` `config.yaml` `env.json`, and
appends one row to `Outputs/registry.csv`.

Every table and figure is regenerated from those files. No figure loads a model;
no script recomputes a metric that `analysis/metrics.py` already defines. That is
what makes the whole result set reproducible from `Outputs/runs/` alone — and why
an existing run directory is refused rather than overwritten.

---

## 6. Before submitting

- [ ] Run Stage 4 on an idle GPU and confirm the same-GFLOPs family lands at
      ≈1.00×. The script prints the check.
- [ ] Confirm the GastroPath data-sharing statement with the clinical
      collaborators, and decide what the data-availability section will say.
- [ ] State in the manuscript that **no hyperparameter tuning was performed for
      any model**, and that six runs reached the 60-epoch cap with validation
      macro-F1 still improving — so Swin-T's 0.8431 is a lower bound and the
      in-domain comparison is budget-limited.
- [ ] Keep the criticism section of [PAPER.md](PAPER.md) in the submission. Every
      item in it is something a reviewer will otherwise raise.
- [ ] T10's literature rows were verified against the source documents; two were
      materially wrong in the first draft. Re-check any row you add.
- [ ] Re-run `check_deliverables.py` and attach `FIGURES_INDEX.md` as
      supplementary material.

