"""
Permanent removal of the gastroair variant and the Kvasir-v2 external set.

This deletes irreversibly, so it verifies before it acts rather than after.
Two guards matter:

  1. "gastroair" is both a model-class name and a variant name. Every run in the
     ablation ladder - including dap_air, the proposed model - has
     model == "gastroair". Matching on the model column would delete the paper.
     The variant column is matched EXACTLY, never by substring.

  2. "Kvasir" names two different things. Kvasir-v2 is the external evaluation
     set being dropped. HyperKvasir is the source of the domain-adaptive
     pretraining checkpoint that dap_air loads - the "DAP" in the proposed
     model. Deleting it would make the proposed model unbuildable, so
     Outputs/dap/ and Data/external/hyperkvasir are explicitly excluded and the
     script asserts the checkpoint still exists when it finishes.

Registry surgery is a read-modify-write, which would silently drop a row if a
training job appended one mid-flight. The script refuses to run while any
eval_external or train process is alive, and re-reads and verifies row counts
after writing.

    python Codes/scripts/purge.py --dry-run     # show what would go
    python Codes/scripts/purge.py --yes         # do it
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))
from contracts import REGISTRY_CSV, RUNS_DIR  # noqa: E402

DROP_VARIANTS = ("gastroair",)          # exact match, never substring
DROP_DATASETS = ("kvasir_v2",)

# Files and directories that go. Anything Kvasir-v2, nothing HyperKvasir.
DROP_PATHS = [
    "Data/external/kvasir_v2",
    "Data/external/kvasir_v2_manifest.csv",
    "Data/external/kvasir_v2_splits.csv",
    "Data/external/kvasir_v2_smoke_manifest.csv",
    "Data/external/kvasir_v2_smoke_splits.csv",
    "Outputs/tables/T11_xai_external_mapping_kvasir_v2.csv",
    "Outputs/tables/T12_external_mapping_kvasir_v2.csv",
    "Outputs/figures/results/R7b_xai_external_kvasir_v2.png",
    "Outputs/figures/results/R7c_faithfulness_kvasir_v2.png",
    # Abandoned research branches. No result in the paper comes from any of
    # these; the live path is baselines.py + gastroair.py + cdc.py.
    "Codes/src/models/uc_swinnet.py",
    "Codes/src/models/uc_vimnet.py",
    "Codes/src/models/vim.py",
    "Codes/src/models/ssm.py",
    "Codes/src/models/class_attention.py",
    "Codes/src/losses/evidential.py",
    "Codes/configs/proposed/uc_swinnet.yaml",
    "Codes/configs/proposed/uc_vimnet.yaml",
    "Codes/configs/proposed/gastroair.yaml",
    "_discarded",
    # Stale outputs naming swin_base, the archived uc_swinnet ablation base.
    # It was bit-exact with swin_tiny (verified on all 5 folds), so the code now
    # names swin_tiny throughout and these two files are regenerated under the
    # new name rather than kept under the old one.
    "Outputs/tables/R12_error_quality_swin_base.csv",
    "Outputs/tables/R12_high_confidence_errors_swin_base.csv",
]

# Never touched, and checked afterwards.
PROTECTED = [
    "Outputs/dap/swin_tiny_hyperkvasir.pt",
    "Data/splits/folds.csv",
]


def busy() -> list[str]:
    """Any training or evaluation process that could append to the registry."""
    try:
        out = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True,
                             text=True, timeout=15, check=True).stdout
    except Exception:                                              # noqa: BLE001
        return ["could not inspect processes - refusing to guess"]
    hits = []
    for line in out.splitlines():
        if ("eval_external.py" in line or "scripts/train.py" in line
                or "run_external_baselines.sh" in line
                or "run_gastroair.sh" in line or "run_baselines.sh" in line):
            hits.append(line.strip())
    return hits


def size_of(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true",
                    help="required to actually delete")
    args = ap.parse_args()
    dry = args.dry_run or not args.yes

    for rel in PROTECTED:
        if not (ROOT / rel).exists():
            print(f"ABORT: protected file already missing: {rel}")
            return 1

    if not dry:
        jobs = busy()
        if jobs:
            print("ABORT: a job that writes the registry is running. Wait for it,\n"
                  "       or the registry rewrite below will silently drop its row.")
            for j in jobs:
                print(f"  {j[:110]}")
            return 1

    # ---------------------------------------------------------------- runs
    reg = pd.read_csv(REGISTRY_CSV)
    before = len(reg)

    # Exact variant match. `str.contains("gastroair")` would also match nothing
    # here, but `reg.model == "gastroair"` would match all 25 ablation runs
    # including the proposed model - that is the mistake this guards against.
    kill_variant = reg.variant.isin(DROP_VARIANTS)
    kill_dataset = reg.dataset.isin(DROP_DATASETS)
    kill = kill_variant | kill_dataset
    keep = reg[~kill]

    print(f"registry: {before} rows")
    print(f"  variant in {DROP_VARIANTS}: {int(kill_variant.sum())} row(s)")
    print(f"  dataset in {DROP_DATASETS}: {int(kill_dataset.sum())} row(s)")
    print(f"  -> keeping {len(keep)}")

    if "dap_air" not in set(keep.variant):
        print("ABORT: dap_air would be removed. That is the proposed model.")
        return 1
    surviving = sorted(set(keep[keep.dataset == "gastropath"].variant))
    print(f"  surviving gastropath variants: {surviving}")

    run_dirs = []
    for _, r in reg[kill].iterrows():
        d = Path(str(r.artifact_dir))
        if not d.is_absolute():
            d = ROOT / d
        if d.exists():
            run_dirs.append(d)
    # Any run directory on disk whose name says gastroair-variant or kvasir, even
    # if the registry lost track of it.
    for d in RUNS_DIR.glob("*"):
        if not d.is_dir():
            continue
        parts = d.name.split("__")
        orphan = (len(parts) >= 3
                  and (parts[1] in DROP_VARIANTS or parts[2] in DROP_DATASETS))
        if orphan and d not in run_dirs:
            print(f"  orphan run dir not in registry: {d.name}")
            run_dirs.append(d)

    freed = sum(size_of(d) for d in run_dirs)
    print(f"  {len(run_dirs)} run directory/ies, {human(freed)}")

    # ---------------------------------------------------------------- paths
    print("\npaths:")
    paths = []
    for rel in DROP_PATHS:
        p = ROOT / rel
        if p.exists():
            s = size_of(p)
            freed += s
            paths.append(p)
            print(f"  {rel}  ({human(s)})")
        else:
            print(f"  {rel}  [absent]")

    print(f"\ntotal to free: {human(freed)}")
    print("protected and untouched:")
    for rel in PROTECTED:
        print(f"  {rel}")

    if dry:
        print("\nDRY RUN - nothing deleted. Re-run with --yes.")
        return 0

    # ---------------------------------------------------------------- delete
    for d in run_dirs:
        shutil.rmtree(d)
    for p in paths:
        shutil.rmtree(p) if p.is_dir() else p.unlink()

    REGISTRY_CSV.with_suffix(".csv.prepurge").write_text(
        REGISTRY_CSV.read_text())
    keep.to_csv(REGISTRY_CSV, index=False)

    # Verify: the write must have landed exactly, and nothing protected moved.
    back = pd.read_csv(REGISTRY_CSV)
    ok = len(back) == len(keep) and not back.variant.isin(DROP_VARIANTS).any() \
        and not back.dataset.isin(DROP_DATASETS).any()
    print(f"\nregistry now {len(back)} rows - "
          + ("verified" if ok else "MISMATCH, restore from .csv.prepurge"))
    for rel in PROTECTED:
        assert (ROOT / rel).exists(), f"protected file lost: {rel}"
    print("protected files intact")
    print(f"freed {human(freed)}")
    print("\nNow regenerate everything that referenced the removed rows:")
    print("  python Codes/src/analysis/significance.py --reference swin_tiny")
    print("  python Codes/src/analysis/external_stats.py --datasets gastrovision")
    print("  python Codes/scripts/build_tables.py")
    print("  python Codes/src/viz/ablation_figures.py")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
