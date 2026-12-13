"""
Stage S2 - write Data/splits/folds.csv, once, then never again.

5 group-aware stratified folds over the manifest.  'fold' is the fold in which
an image is TEST; 'val_fold' is a second group-aware stratified assignment
giving each fold its own validation set drawn from the other four folds, so for
fold k:  test = fold==k, val = val_fold==k, train = the rest, and all three are
disjoint at the level of whole pseudo-groups.

The file is FROZEN once written.  Every baseline, ablation and proposed run in
the paper is compared on these exact folds, so overwriting it silently would
invalidate every run already sitting in Outputs/runs without leaving a trace.
Hence the refusal below and the --force escape hatch.

    python Codes/scripts/build_splits.py
    python Codes/scripts/build_splits.py --dry-run      # verify, write nothing
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contracts import MANIFEST, N_FOLDS, PROJECT_ROOT, SPLIT_SEED, SPLITS_CSV  # noqa: E402
from data.splits import (REPORT_JSON, build_splits, print_report,  # noqa: E402
                         verify_splits, write_splits)


def rel(path: Path) -> str:
    """Paths in the report stay project-relative so it is machine-portable."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--out", type=Path, default=SPLITS_CSV)
    ap.add_argument("--report", type=Path, default=None,
                    help="default: split_report.json beside --out")
    ap.add_argument("--seed", type=int, default=SPLIT_SEED,
                    help="leave at the contract seed unless you intend to "
                         "define a different set of folds")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing folds.csv, invalidating every "
                         "run that used the old one")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and verify, write nothing")
    args = ap.parse_args()

    out = args.out.resolve()
    report_path = (args.report.resolve() if args.report
                   else out.parent / REPORT_JSON.name)

    if out.exists() and not args.force and not args.dry_run:
        print(f"REFUSING to overwrite {out}", file=sys.stderr)
        print("  These folds are frozen: every model in the paper is compared "
              "on them, so\n  regenerating them invalidates every run in "
              "Outputs/runs and every paired\n  statistic in T7.", file=sys.stderr)
        print("  Pass --force if that is genuinely what you want, or --dry-run "
              "to rebuild\n  and verify without writing.", file=sys.stderr)
        return 1
    if args.seed != SPLIT_SEED:
        print(f"WARNING: seed {args.seed} != contract SPLIT_SEED {SPLIT_SEED}; "
              "these will not be the paper's folds.")
    if args.force and out.exists():
        print(f"WARNING: --force given, overwriting {out}. Every existing run "
              "trained on the old folds is now unusable.")

    print(f"manifest  {args.manifest}")
    print(f"folds     {out}")
    print(f"seed      {args.seed}   n_folds {N_FOLDS}\n")

    df = build_splits(args.manifest, n_folds=N_FOLDS, seed=args.seed)
    report = verify_splits(df, n_folds=N_FOLDS)
    print_report(report)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": rel(args.manifest),
        "folds_csv": rel(out),
        "seed": int(args.seed),
        "splitter": "sklearn.model_selection.StratifiedGroupKFold(shuffle=True) "
                    "for 'fold'; least-loaded per-class group assignment over the "
                    "four non-test folds for 'val_fold'",
        **report,
    }

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    write_splits(df, out, force=args.force)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nwrote {out}  ({len(df)} rows)")
    print(f"wrote {report_path}")
    print("\nThese folds are now frozen. Read them with "
          "data.splits.load_splits(fold).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
