"""
Stage S10 entry point - scan the external datasets, freeze the label mapping and
write everything the cross-dataset evaluation reads.

    python Codes/scripts/build_external_manifests.py
    python Codes/scripts/build_external_manifests.py --dataset gastrovision
    python Codes/scripts/build_external_manifests.py --limit-per-class 20   # smoke

Writes, in this order:

    Data/external/label_mapping.json      every mapping decision, its rationale,
                                          every exclusion, the caveats, and the
                                          disk-vs-recorded verification report
    Outputs/tables/T6_label_mapping.csv   the same as one row per folder
    Data/external/<name>_manifest.csv     one row per MAPPED image, with the six
                                          PLAN.md 3.7 acquisition descriptors, so
                                          the 0.5137 confound floor can be
                                          recomputed on external data
    Data/external/<name>_splits.csv       stratified 60/20/20 for fine-tuning

The mapping is the part a reviewer attacks first, so nothing about it is decided
here: data/external.py owns it and this script only reports it, checks it against
what is actually on disk, and writes it down.  A folder that is on disk with no
mapping decision, or a mapping entry with no folder, is a hard failure - the run
stops rather than quietly evaluating on a set it cannot describe.

Counts recorded when the datasets were downloaded are compared with disk and any
difference is printed loudly.  A difference is not automatically an error: three
GastroVision folders carry a macOS .DS_Store, so a recorded count taken with a
plain file count sits one above the number of images.  The report lists the
non-image files alongside the mismatch so the reader can tell the two cases apart
instead of guessing.

A plain run produces the real artifacts, not a smoke test: it decodes every
mapped image (3,383 GastroVision) and takes about 100 s here.
--limit-per-class truncates every folder and IS a smoke test; it writes to
<name>_smoke_manifest.csv and <name>_smoke_splits.csv so a truncated manifest can
never be mistaken for, or overwrite, the real one.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contracts import CLASS_NAMES, SPLIT_SEED  # noqa: E402
from data import external as ext  # noqa: E402


def print_verification(report: dict) -> None:
    """The disk-vs-recorded comparison. Loud on any disagreement."""
    print(f"  root  {report['root']}")
    print(f"  folders on disk {report['n_folders_on_disk']} "
          f"(recorded {report['n_folders_recorded']})   "
          f"images {report['n_images_on_disk']} "
          f"(recorded {report['n_images_recorded']})"
          f"{'' if report['total_matches_recorded'] else '   <-- TOTAL DIFFERS'}")

    for key, label in (("folders_recorded_but_missing", "recorded but MISSING from disk"),
                       ("folders_on_disk_but_not_recorded", "on disk but NOT recorded"),
                       ("folders_on_disk_with_no_mapping_decision",
                        "on disk with NO mapping decision  [FATAL]"),
                       ("folders_decided_but_not_on_disk",
                        "decided in data/external.py but NOT on disk  [FATAL]")):
        if report[key]:
            print(f"  !! {len(report[key])} folder(s) {label}:")
            for name in report[key]:
                print(f"       {name}")

    if report["count_mismatches"]:
        print(f"  !! {len(report['count_mismatches'])} count mismatch(es) "
              "vs the recorded numbers:")
        for m in report["count_mismatches"]:
            other = (f"; folder also holds {len(m['non_image_files'])} non-image "
                     f"file(s): {', '.join(m['non_image_files'])}"
                     if m["non_image_files"] else "")
            print(f"       {m['external_class']}: recorded {m['recorded']}, "
                  f"found {m['found_on_disk']} ({m['delta']:+d}){other}")
    else:
        print("  every recorded per-class count matches disk")


def print_mapping(dataset: str, counts: dict) -> None:
    """Per-external-class counts with the decision taken for each."""
    mapped = ext.LABEL_MAP[dataset]
    print(f"  {'external class':<54}{'n':>6}  decision")
    print("  " + "-" * 84)
    for name in sorted(counts, key=lambda k: (-counts[k], k)):
        if name in mapped:
            decision = f"-> {mapped[name]}"
        elif name in ext.EXCLUSIONS[dataset]:
            decision = "excluded"
        else:
            decision = "UNDECIDED"
        print(f"  {name[:54]:<54}{counts[name]:>6}  {decision}")

    n_mapped = sum(v for k, v in counts.items() if k in mapped)
    print("  " + "-" * 84)
    print(f"  {'TOTAL':<54}{sum(counts.values()):>6}  "
          f"{n_mapped} mapped / {sum(counts.values()) - n_mapped} excluded")

    cov = ext.coverage(dataset, counts)
    n_classes = len(set(mapped.values()))
    print(f"\n  {n_classes}-class evaluation on {dataset}:")
    for c in CLASS_NAMES:
        v = cov[c]
        sources = sorted(k for k, o in mapped.items() if o == c)
        src = "  <- " + " + ".join(sources) if sources else ""
        print(f"    {c:<14}{str(v):>14}{src}")


def print_split_report(report: dict) -> None:
    print(f"  {len(report['per_split'])} splits over {report['n']} images, "
          f"{report['n_dup_groups']} dup_groups "
          f"({report['n_exact_duplicate_images']} exact-duplicate images)")
    # A class the dataset does not contain prints n/a, not 0: 0 reads as "the
    # split got none of them", which is a different statement.
    present = {c for c in CLASS_NAMES
               if any(report["per_split"][s]["counts"][c] for s in report["per_split"])}
    print(f"  {'split':<7}{'n':>7}" + "".join(f"{c:>14}" for c in CLASS_NAMES))
    for name in ("train", "val", "test"):
        s = report["per_split"][name]
        cells = "".join(f"{s['counts'][c] if c in present else 'n/a':>14}"
                        for c in CLASS_NAMES)
        print(f"  {name:<7}{s['n']:>7}{cells}")
    d = report["dup_group_overlap"]
    ok = all(v == 0 for v in d.values())
    print(f"  dup_group overlap  train/val={d['train_val']}  "
          f"train/test={d['train_test']}  val/test={d['val_test']}"
          f"   -> {'DISJOINT' if ok else 'LEAKING'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all",
                    choices=("all",) + ext.DATASET_NAMES)
    ap.add_argument("--limit-per-class", type=int, default=None,
                    help="truncate every folder - SMOKE TEST only; writes to "
                         "<name>_smoke_manifest.csv")
    ap.add_argument("--seed", type=int, default=SPLIT_SEED,
                    help="seed for the fine-tuning split; leave at the contract "
                         "seed unless you intend a different partition")
    ap.add_argument("--mapping-only", action="store_true",
                    help="write label_mapping.json and T6 only, decode nothing")
    ap.add_argument("--no-splits", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing <name>_splits.csv, invalidating "
                         "anything fine-tuned on the old partition")
    args = ap.parse_args()

    if args.limit_per_class is not None and args.limit_per_class < 1:
        ap.error("--limit-per-class must be >= 1")

    names = ext.DATASET_NAMES if args.dataset == "all" else (args.dataset,)
    suffix = "_smoke" if args.limit_per_class is not None else ""
    if suffix:
        print("SMOKE TEST: --limit-per-class is set, so the manifests below are "
              "truncated samples, not results.\n")

    # ---- scan and verify --------------------------------------------------
    scans, fatal = {}, []
    for name in names:
        print("=" * 88)
        print(f"{name}")
        print("=" * 88)
        scans[name] = ext.scan_classes(name)
        report = ext.verify_dataset(name)
        print_verification(report)
        if report["fatal"]:
            fatal.append(name)
        counts = {k: len(v["files"]) for k, v in scans[name].items()}
        print()
        print_mapping(name, counts)
        print()
        for note in ext.DATASET_NOTES[name]:
            print(textwrap.fill(note, 86, initial_indent="  ",
                                subsequent_indent="  "))
            print()

    if fatal:
        print(f"REFUSING TO CONTINUE: {', '.join(fatal)} has folders with no "
              "mapping decision, or mapping entries with no folder. Fix "
              "LABEL_MAP / EXCLUSIONS in Codes/src/data/external.py first.")
        return 1

    # ---- the audit artifacts ----------------------------------------------
    table = ext.mapping_table(names, scans)
    problems = ext.check_mapping_rows(table.to_dict("records"))
    print("=" * 88)
    print("mapping audit")
    print("=" * 88)
    folders = table[~table["external_class"].str.startswith(ext.NOTE_PREFIX)]
    print(f"  {len(folders)} folder rows, {len(table) - len(folders)} note rows")
    print(f"  mapped   {int((folders['mapped_to'] != '').sum())}")
    print(f"  excluded {int((folders['excluded_reason'] != '').sum())}")
    if problems:
        print("  !! table problems:")
        for p in problems:
            print(f"       {p}")
        print("REFUSING TO CONTINUE: the mapping table is not sound.")
        return 1
    print("  [ok] every external class appears exactly once, and is either "
          "mapped with a rationale or excluded with a reason")

    payload = ext.mapping_report(names)
    ext.LABEL_MAPPING_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(ext.LABEL_MAPPING_JSON, "w") as fh:
        json.dump(payload, fh, indent=2)
    ext.T6_MAPPING_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(ext.T6_MAPPING_CSV, index=False)
    written = [ext.LABEL_MAPPING_JSON, ext.T6_MAPPING_CSV]

    # ---- manifests and splits ---------------------------------------------
    if not args.mapping_only:
        for name in names:
            print()
            print("=" * 88)
            print(f"{name}: manifest")
            print("=" * 88)
            df = ext.build_manifest(name, limit_per_class=args.limit_per_class)
            out = ext.manifest_path(name, suffix)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            written.append(out)
            print(f"  {len(df)} rows -> {ext.rel_path(out)}")
            q = df[list(ext.quality_module().FEATURES)]
            print("  quality descriptors, mean per class "
                  "(the columns the confound floor is recomputed from):")
            print("    " + f"{'class':<14}" + "".join(f"{c:>15}" for c in q.columns))
            for c in CLASS_NAMES:
                sub = q[df["cls"] == c]
                if not len(sub):
                    continue
                print(f"    {c:<14}"
                      + "".join(f"{sub[col].mean():>15.4f}" for col in q.columns))

            if args.no_splits:
                continue
            sp_out = ext.splits_path(name, suffix)
            if sp_out.exists() and not args.force:
                print(f"  splits: {ext.rel_path(sp_out)} exists, not overwritten "
                      "(pass --force to replace it)")
                continue
            try:
                sp = ext.build_external_splits(df, seed=args.seed)
            except ValueError as exc:
                print(f"  splits: not built - {exc}")
                continue
            rep = ext.verify_external_splits(sp)
            sp.to_csv(sp_out, index=False)
            written.append(sp_out)
            print(f"\n  splits (seed {args.seed}):")
            print_split_report(rep)
            print(f"  -> {ext.rel_path(sp_out)}")

    print()
    print("=" * 88)
    for p in written:
        print(f"wrote {ext.rel_path(p)}")
    if suffix:
        print("\nThese are SMOKE artifacts (--limit-per-class). Re-run without it "
              "for the real manifests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
