"""
Stage S10 - the external datasets, and the label mapping the whole cross-dataset
evaluation rests on.

One set is wired up:

    gastrovision  8,000 images, 27 folders, two centres (Baerum, Norway and
                  Karolinska, Sweden).  All five GastroPath classes are
                  representable, Cancer included.

THE LEAKAGE WARNING THAT CONSTRAINS IT.  DAP pretraining used HyperKvasir
(Outputs/dap/swin_tiny_hyperkvasir.pt), and one of GastroVision's two centres is
Baerum Hospital - also HyperKvasir's source.  No image-level overlap check has
been run, so "external" here means "not a dataset known to contain the
pretraining images", not "an unseen centre".  That sentence is written into
label_mapping.json and into T6_label_mapping.csv, not just into this docstring,
because a caveat that lives only in a comment is a caveat that will be dropped on
the way to the manuscript.

THE MAPPING PRINCIPLE.  A folder maps onto a GastroPath class when it shows the
same diagnostic finding in the same anatomical region that class covers; where
the region differs it is excluded, with the reason and the rejected alternative
recorded.  Every one of the 27 folders gets a row - mapped or excluded, never
absent, never silently guessed.  Reviewers will attack this table before anything
else in the external validation, so it is data (Data/external/label_mapping.json,
Outputs/tables/T6_label_mapping.csv), not code.

One consequence is worth stating up front because it bounds what the T6 numbers
can mean: GastroVision's only malignancy folder is Colorectal cancer, while
GastroPath's Cancer class is anatomically heterogeneous, so the Cancer row is a
site-restricted subset of the class rather than the class.

GEOMETRY.  GastroPath frames are 512x512 and letterboxed by frame.py.  External
frames are 768x576, 720x576, 1280x1024 and more, i.e. not square.  Resizing them
straight to a square would stretch the aperture into a shape the model has never
seen, so the default here pads to square with black first - the same colour and
the same geometry as GastroPath's own letterbox - and only then resizes.  The
alternative ("stretch") is kept behind a flag and whichever was used is recorded
in the artifacts, because it is a preprocessing choice that changes the numbers.

WHAT IS NOT DONE HERE, AND WHY.  The main dataset's leakage control is DINOv2
embeddings + complete-linkage clustering at cosine d=0.15 (PLAN.md 3.2).  That is
NOT redone for the external sets.  The threshold was chosen by inspecting a sweep
on GastroPath; carrying it across to a different centre, scope and colour
pipeline without re-running that sweep would assert a calibration nobody
measured, and pHash single-linkage - the cheap substitute - was measured and
rejected on this project for chaining (a cluster exploding from 4 images to 803
across two threshold steps).  So the external split builder groups on
exact-duplicate images only (identical decoded pixels).  That is strictly weaker:
two frames of the same lesion seconds apart will not be grouped, so a model
fine-tuned on an external split may be flattered by within-procedure similarity.
The zero-shot evaluation - the primary use of these sets - is unaffected, because
there the whole dataset is test.  This limitation belongs in the paper.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from contracts import CLASS_NAMES, CLASS_TO_IDX, PROJECT_ROOT, SPLIT_SEED
from data.transforms import AUGMENT_MODES, build_transform, describe_transform

Image.MAX_IMAGE_PIXELS = None

DATASET_NAMES = ("gastrovision",)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

EXTERNAL_DIR = PROJECT_ROOT / "Data" / "external"
LABEL_MAPPING_JSON = EXTERNAL_DIR / "label_mapping.json"
T6_MAPPING_CSV = PROJECT_ROOT / "Outputs" / "tables" / "T6_label_mapping.csv"

# The download nests the class folders one level below the published layout, so
# the deeper candidate is tried first.  Same table as viz/xai_external.py's
# EXTERNAL_ROOTS; if one is edited the other must be too.
ROOT_CANDIDATES = {
    "gastrovision": ("Data/external/gastrovision/dataset/Gastrovision",
                     "Data/external/gastrovision/dataset"),
}

MANIFEST_COLUMNS = (
    "relpath", "external_class", "cls", "label", "width", "height",
    "pixel_sha1", "dup_group",
    "blur_lap_var", "brightness", "contrast", "saturation",
    "specular_frac", "fov_frac",
)
EXT_SPLIT_COLUMNS = ("relpath", "external_class", "cls", "label",
                     "dup_group", "split")
T6_COLUMNS = ("dataset", "external_class", "n_images", "mapped_to",
              "rationale", "excluded_reason")

# Rows in T6 whose external_class starts with this prefix are dataset-level
# caveats, not folders on disk.  They ride in the same table so a reader cannot
# meet the mapping without meeting the caveats.
NOTE_PREFIX = "NOTE"

GEOMETRIES = ("pad", "stretch")


# --------------------------------------------------------------------------
# 1. what the project recorded at download time
# --------------------------------------------------------------------------
# Counts as recorded when these sets were fetched.  They are NOT trusted: disk
# is scanned and any disagreement is reported, because a half-finished download
# is exactly the failure that turns into a silently wrong external result.  A
# None means the folder was recorded by name but never by count.

RECORDED_COUNTS = {
    "gastrovision": {
        "Normal mucosa and vascular pattern in the large bowel": 1467,
        "Accessory tools": 1266,
        "Normal stomach": 969,
        "Small bowel_terminal ileum": 846,
        "Colon polyps": 820,
        "Pylorus": 393,
        "Gastroesophageal_junction_normal z-line": 330,
        "Dyed-resection-margins": 246,
        "Duodenal bulb": 205,
        "Ileocecal valve": 200,
        "Blood in lumen": 171,
        "Dyed-lifted-polyps": 141,
        "Normal esophagus": 140,
        "Colorectal cancer": 139,
        "Cecum": 113,
        "Esophagitis": 107,
        "Barrett's esophagus": 95,
        "Resected polyps": 93,
        "Retroflex rectum": 67,
        "Gastric polyps": 66,
        "Colon diverticula": None,
        "Mucosal inflammation large bowel": None,
        "Resection margins": None,
        "Angiectasia": None,
        "Erythema": None,
        "Esophageal varices": None,
        "Ulcer": None,
    },
}

RECORDED_TOTALS = {"gastrovision": 8000}


# --------------------------------------------------------------------------
# 2. the mapping - the single most challengeable decision in T6
# --------------------------------------------------------------------------

LABEL_MAP = {
    "gastrovision": {
        "Colorectal cancer": "Cancer",
        "Esophagitis": "Gerd",
        "Gastroesophageal_junction_normal z-line": "Gerd Normal",
        "Normal esophagus": "Gerd Normal",
        "Colon polyps": "Polyp",
        "Normal mucosa and vascular pattern in the large bowel": "Polyp Normal",
        "Cecum": "Polyp Normal",
        "Ileocecal valve": "Polyp Normal",
        "Retroflex rectum": "Polyp Normal",
    },
}

RATIONALE = {
    "gastrovision": {
        "Colorectal cancer":
            "The only malignancy folder in GastroVision. GastroPath's Cancer "
            "class is anatomically heterogeneous (upper and lower GI), so this "
            "row tests a site-restricted subset of it: a low Cancer recall here "
            "may be site shift rather than a failure to detect malignancy.",
        "Esophagitis":
            "Erosive reflux oesophagitis, which is what GastroPath's Gerd class "
            "depicts. Rejected alternative: also folding in Barrett's "
            "oesophagus, a complication of chronic reflux - see its row.",
        "Gastroesophageal_junction_normal z-line":
            "A normal Z-line at the gastro-oesophageal junction is the negative "
            "finding of the reflux examination, which is what Gerd Normal "
            "records.",
        "Normal esophagus":
            "Normal oesophageal mucosa - the same negative finding, seen away "
            "from the junction. Rejected alternative: restricting Gerd Normal to "
            "Z-line views only (330 images), which would turn the class into one "
            "anatomical view rather than 'no reflux disease'.",
        "Colon polyps":
            "Colorectal polyps, the lesion GastroPath's Polyp class depicts.",
        "Normal mucosa and vascular pattern in the large bowel":
            "Normal colonic mucosa - the negative finding of the polyp "
            "examination, which is what Polyp Normal records.",
        "Cecum":
            "A normal large-bowel view with no polyp. Rejected alternative: "
            "excluding the three normal large-bowel landmark folders (Cecum, "
            "Ileocecal valve, Retroflex rectum; 380 images) on the grounds that "
            "they test landmark recognition rather than absence of a lesion. "
            "Rejected because it would leave Polyp Normal mapped from the single "
            "'Normal mucosa and vascular pattern in the large bowel' folder, "
            "turning the class into one view of the colon rather than 'no polyp "
            "in the large bowel' - the same reason Gerd Normal is not restricted "
            "to Z-line views.",
        "Ileocecal valve":
            "A normal large-bowel view with no polyp; same rule as Cecum.",
        "Retroflex rectum":
            "A normal large-bowel view with no polyp; same rule as Cecum.",
    },
}

EXCLUSIONS = {
    "gastrovision": {
        "Accessory tools":
            "Instruments in the lumen, not mucosa - carries no diagnostic label "
            "among our five.",
        "Angiectasia":
            "A vascular lesion of the bowel wall with no GastroPath counterpart.",
        "Barrett's esophagus":
            "Premalignant intestinal metaplasia and a complication of CHRONIC "
            "reflux. Mapping it to Gerd would widen that class beyond erosive "
            "oesophagitis; mapping it to Cancer would call a premalignant lesion "
            "malignant. Both alternatives were rejected, so it is excluded and "
            "reported rather than absorbed.",
        "Blood in lumen":
            "A finding, not one of our five diagnostic categories - the "
            "underlying diagnosis is not stated.",
        "Colon diverticula":
            "Large-bowel pathology that is neither a polyp nor normal mucosa.",
        "Duodenal bulb":
            "Duodenal anatomy; GastroPath covers oesophagus and large bowel.",
        "Dyed-lifted-polyps":
            "Chromoendoscopy. Indigo carmine dominates the colour and contrast "
            "statistics and GastroPath contains no dyed frames; PLAN.md 3.7 "
            "measured that six low-level acquisition descriptors alone reach "
            "0.5137 grouped accuracy on GastroPath, so scoring dyed frames would "
            "measure dye robustness rather than lesion transfer. Rejected "
            "alternative: mapping to Polyp (+141 images), which would put a "
            "colour shift no GastroPath image contains inside the Polyp row.",
        "Dyed-resection-margins":
            "Chromoendoscopy and post-resection tissue - both reasons given for "
            "Dyed-lifted-polyps and Resected polyps apply.",
        "Erythema":
            "The site is not stated and most frames are gastric; mapping to Gerd "
            "would assume oesophageal erythema.",
        "Esophageal varices":
            "Portal hypertension, not reflux disease.",
        "Gastric polyps":
            "A polyp, but gastric. GastroPath's polyp arm is colorectal and its "
            "Polyp Normal control is large bowel only, so mapping gastric polyps "
            "into Polyp would let gastric mucosa itself predict 'Polyp' with no "
            "gastric negative class to balance it. Whether GastroPath's Polyp "
            "class contains any gastric polyps could not be verified from its "
            "labels, so the conservative choice is taken; the rejected "
            "alternative (+65 images into Polyp) is recorded here so anyone can "
            "recompute with it.",
        "Mucosal inflammation large bowel":
            "Colitis; GastroPath has no inflammatory bowel class.",
        "Normal stomach":
            "Gastric normal mucosa. GastroPath's two normal classes are "
            "oesophageal (Gerd Normal) and large bowel (Polyp Normal); there is "
            "no gastric normal class to map onto.",
        "Pylorus":
            "A gastric landmark; same reason as Normal stomach.",
        "Resected polyps":
            "Post-resection tissue - the lesion being classified has been "
            "removed.",
        "Resection margins":
            "Post-resection tissue; same reason as Resected polyps.",
        "Small bowel_terminal ileum":
            "Small-bowel anatomy. It is reached at colonoscopy but it is not "
            "large bowel, so it does not belong in Polyp Normal.",
        "Ulcer":
            "Aetiology and site are not stated. An ulcer may be peptic, "
            "malignant or drug-related, so it straddles Cancer and Gerd.",
    },
}

# Dataset-level caveats.  These become NOTE rows in T6 and a block in
# label_mapping.json, so they travel with the numbers they qualify.
DATASET_NOTES = {
    # The leakage note is first, and mapping_report() publishes that element as
    # the payload's top-level leakage_warning; keep it in position 0.
    "gastrovision": [
        "EXTERNAL, NOT UNSEEN. One of GastroVision's two centres is Baerum "
        "Hospital (Norway), which is also the source of HyperKvasir, and "
        "HyperKvasir was used for DAP pretraining "
        "(Outputs/dap/swin_tiny_hyperkvasir.pt). No image-level overlap check "
        "has been run, so 'external' means 'not a dataset known to contain the "
        "pretraining images', not 'unseen centre'. It is the only external set "
        "this project evaluates, so there is no second set to fall back on.",
        "SITE-RESTRICTED CANCER. Cancer is mapped from Colorectal cancer only. "
        "GastroPath's Cancer class is not restricted to the colon, so the Cancer "
        "row here tests a subset of that class, not the class.",
    ],
}

MAPPING_PRINCIPLE = (
    "A folder maps onto a GastroPath class when it shows the same diagnostic "
    "finding in the same anatomical region that class covers. Where the region "
    "differs, or where the finding is not one of the five, the folder is "
    "excluded with a reason. Every folder on disk has exactly one row here; "
    "nothing is silently dropped and no ambiguous folder is silently guessed."
)


def mapping_for(dataset: str) -> dict:
    """
    {external_class: GastroPath class} for one dataset.

    This is the accessor viz/xai_external.py looks for first, so that the figure
    and T6 cannot end up disagreeing about which folder is "Polyp".
    """
    _check_dataset(dataset)
    return dict(LABEL_MAP[dataset])


def _check_dataset(dataset: str) -> None:
    if dataset not in DATASET_NAMES:
        raise ValueError(f"unknown external dataset {dataset!r}; "
                         f"choose from {DATASET_NAMES}")


# --------------------------------------------------------------------------
# 3. scanning and verification
# --------------------------------------------------------------------------

def resolve_root(dataset: str) -> Path:
    """First candidate root that exists and actually holds class folders."""
    _check_dataset(dataset)
    tried = []
    for rel in ROOT_CANDIDATES[dataset]:
        root = PROJECT_ROOT / rel
        tried.append(str(root))
        if root.is_dir() and any(p.is_dir() for p in root.iterdir()):
            return root
    raise FileNotFoundError(
        f"no class folders found for {dataset!r}; tried " + ", ".join(tried))


def scan_classes(dataset: str, root: Path | None = None) -> dict:
    """
    {folder name: {"files": [relpath, ...], "other": [name, ...]}} from disk.

    Files are listed by extension and sorted, so the manifest row order is a
    property of the filesystem contents rather than of iteration order.  Files
    that are not images are counted separately instead of ignored: three
    GastroVision folders carry a macOS .DS_Store, which is exactly the sort of
    thing that makes a recorded count disagree with disk by one.
    """
    root = Path(root) if root is not None else resolve_root(dataset)
    out = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files, other = [], []
        for p in sorted(folder.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() in IMAGE_EXTS:
                files.append(f"{folder.name}/{p.name}")
            else:
                other.append(p.name)
        out[folder.name] = {"files": files, "other": other}
    return out


def verify_dataset(dataset: str, root: Path | None = None) -> dict:
    """
    Compare disk against RECORDED_COUNTS and return the report.

    Deliberately does not raise on a count mismatch.  A mismatch is a finding,
    not a crash: it may be a partial download or it may be a stray metadata
    file, and the caller decides.  A folder that is present on disk but absent
    from the mapping IS fatal, because it would be silently unlabelled, so that
    one is flagged as an error rather than a note.
    """
    _check_dataset(dataset)
    root = Path(root) if root is not None else resolve_root(dataset)
    scan = scan_classes(dataset, root)
    recorded = RECORDED_COUNTS[dataset]
    known = set(LABEL_MAP[dataset]) | set(EXCLUSIONS[dataset])

    mismatches = []
    for name in sorted(scan):
        want = recorded.get(name)
        found = len(scan[name]["files"])
        if want is not None and want != found:
            mismatches.append({
                "external_class": name,
                "recorded": int(want),
                "found_on_disk": int(found),
                "delta": int(found - want),
                "non_image_files": list(scan[name]["other"]),
            })

    found_total = sum(len(v["files"]) for v in scan.values())
    report = {
        "dataset": dataset,
        "root": rel_path(root),
        "n_folders_on_disk": len(scan),
        "n_folders_recorded": len(recorded),
        "n_images_on_disk": int(found_total),
        "n_images_recorded": int(RECORDED_TOTALS[dataset]),
        "folders_recorded_but_missing": sorted(set(recorded) - set(scan)),
        "folders_on_disk_but_not_recorded": sorted(set(scan) - set(recorded)),
        "folders_on_disk_with_no_mapping_decision": sorted(set(scan) - known),
        "folders_decided_but_not_on_disk": sorted(known - set(scan)),
        "count_mismatches": mismatches,
        "non_image_files": {k: v["other"] for k, v in scan.items() if v["other"]},
        "per_class_on_disk": {k: len(v["files"]) for k, v in scan.items()},
    }
    report["total_matches_recorded"] = bool(
        found_total == RECORDED_TOTALS[dataset])
    report["fatal"] = bool(report["folders_on_disk_with_no_mapping_decision"]
                           or report["folders_decided_but_not_on_disk"])
    return report


def rel_path(path) -> str:
    """Project-relative where possible, so artifacts stay machine-portable."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------
# 4. the audit artifacts
# --------------------------------------------------------------------------

def mapping_rows(dataset: str, counts: dict) -> list[dict]:
    """
    T6 rows for one dataset: one per folder, plus the NOTE rows.

    Invariant, checked by the caller: on a folder row exactly one of mapped_to
    and excluded_reason is non-empty, and rationale is filled only when
    mapped_to is.  NOTE rows carry their text in rationale and are exempt.
    """
    _check_dataset(dataset)
    rows = []
    for note in DATASET_NOTES[dataset]:
        rows.append({"dataset": dataset,
                     "external_class": f"{NOTE_PREFIX} (not a folder)",
                     "n_images": 0, "mapped_to": "",
                     "rationale": note, "excluded_reason": ""})

    mapped = LABEL_MAP[dataset]
    n_mapped = sum(1 for c in counts if c in mapped)
    rows.append({
        "dataset": dataset,
        "external_class": f"{NOTE_PREFIX} (not a folder)",
        "n_images": 0, "mapped_to": "",
        "rationale": (f"COVERAGE. {len(counts)} folders on disk: {n_mapped} map "
                      f"onto GastroPath's five classes and "
                      f"{len(counts) - n_mapped} are excluded. Every folder has "
                      f"exactly one row in this table."),
        "excluded_reason": "",
    })

    for name in sorted(counts):
        n = int(counts[name])
        if name in mapped:
            rows.append({"dataset": dataset, "external_class": name,
                         "n_images": n, "mapped_to": mapped[name],
                         "rationale": RATIONALE[dataset][name],
                         "excluded_reason": ""})
        elif name in EXCLUSIONS[dataset]:
            rows.append({"dataset": dataset, "external_class": name,
                         "n_images": n, "mapped_to": "", "rationale": "",
                         "excluded_reason": EXCLUSIONS[dataset][name]})
        else:
            # verify_dataset flags this as fatal; the row exists so the failure
            # is visible in the artifact a reviewer reads, not only in a log.
            rows.append({"dataset": dataset, "external_class": name,
                         "n_images": n, "mapped_to": "", "rationale": "",
                         "excluded_reason": "UNDECIDED - this folder is on disk "
                                            "but has no entry in LABEL_MAP or "
                                            "EXCLUSIONS in data/external.py"})

    for our in CLASS_NAMES:
        if our not in set(mapped.values()):
            rows.append({
                "dataset": dataset,
                "external_class": f"{NOTE_PREFIX} (no folder for this class)",
                "n_images": 0, "mapped_to": "", "rationale": "",
                "excluded_reason": (
                    f"NOT AVAILABLE - {dataset} has no folder that maps onto "
                    f"GastroPath's {our!r} class, so this is a "
                    f"{len(set(mapped.values()))}-class evaluation "
                    f"({', '.join(sorted(set(mapped.values()), key=CLASS_NAMES.index))}). "
                    f"The {our} row of any {dataset} result must read 'not "
                    f"available'; it must never be filled with a zero."),
            })
    return rows


def check_mapping_rows(rows: list[dict]) -> list[str]:
    """Every problem in the T6 table, as strings. Empty means the table is sound."""
    problems = []
    seen = {}
    for r in rows:
        if str(r["external_class"]).startswith(NOTE_PREFIX):
            continue
        key = (r["dataset"], r["external_class"])
        seen[key] = seen.get(key, 0) + 1
        has_map = bool(str(r["mapped_to"]).strip())
        has_excl = bool(str(r["excluded_reason"]).strip())
        if has_map == has_excl:
            problems.append(f"{key}: needs exactly one of mapped_to / "
                            f"excluded_reason, has both or neither")
        if has_map and not str(r["rationale"]).strip():
            problems.append(f"{key}: mapped to {r['mapped_to']!r} with no rationale")
        if has_map and r["mapped_to"] not in CLASS_NAMES:
            problems.append(f"{key}: mapped_to {r['mapped_to']!r} is not a "
                            "CLASS_NAMES member")
    for key, n in seen.items():
        if n != 1:
            problems.append(f"{key}: appears {n} times, must appear exactly once")
    return problems


def mapping_table(datasets=DATASET_NAMES, scans: dict | None = None) -> pd.DataFrame:
    """T6_label_mapping.csv as a frame. Counts come from disk, never from memory."""
    rows = []
    for name in datasets:
        scan = (scans or {}).get(name) or scan_classes(name)
        counts = {k: len(v["files"]) for k, v in scan.items()}
        rows.extend(mapping_rows(name, counts))
    return pd.DataFrame(rows, columns=list(T6_COLUMNS))


def coverage(dataset: str, counts: dict) -> dict:
    """
    {our class: n images} in CLASS_NAMES order, "not available" where the
    external set has no folder for that class.

    A string rather than 0 on purpose: 0 reads as "the model got none of them",
    which is a different claim from "the dataset does not contain them".
    """
    mapped = LABEL_MAP[dataset]
    out = {}
    for our in CLASS_NAMES:
        sources = [e for e, o in mapped.items() if o == our]
        out[our] = (sum(int(counts.get(e, 0)) for e in sources) if sources
                    else "not available")
    return out


def mapping_report(datasets=DATASET_NAMES) -> dict:
    """The full label_mapping.json payload: every decision, machine-readable."""
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "class_names": list(CLASS_NAMES),
        "mapping_principle": MAPPING_PRINCIPLE,
        "preprocessing": {
            "geometry_default": "pad",
            "geometry_note": (
                "External frames are not square (768x576, 720x576, 1280x1024 "
                "and others) while GastroPath frames are 512x512 letterboxed. "
                "'pad' zero-pads to square before resizing, reproducing "
                "GastroPath's black letterbox; 'stretch' resizes directly and "
                "distorts the aperture. Whichever a run used is recorded by "
                "ExternalDataset.describe()."),
            "normalisation": "ImageNet mean/std, via data.transforms - identical "
                             "to the GastroPath eval pipeline",
            "quality_features": (
                "The six PLAN.md 3.7 descriptors are computed by "
                "preprocess/confound_probe.quality_metrics on the NATIVE image, "
                "the same code and the same kind of input as the GastroPath "
                "manifest. blur_lap_var scales with resolution and fov_frac "
                "depends on the native aspect ratio, so an external confound "
                "floor is a WITHIN-dataset number: refit the probe on external "
                "features, never transfer a probe fitted on GastroPath."),
        },
        # Promoted out of the per-dataset notes to the top level of the payload
        # so a reader of label_mapping.json meets it before any count: the only
        # external set shares a centre (Baerum) with the HyperKvasir corpus used
        # for DAP pretraining, which bounds what "external" can claim here.
        "leakage_warning": DATASET_NOTES["gastrovision"][0],
        "near_duplicate_control": (
            "External splits group on exact-duplicate images only (identical "
            "decoded pixels). The main dataset's DINOv2 + complete-linkage "
            "pseudo-grouping (PLAN.md 3.2) is NOT redone here: its d=0.15 "
            "threshold was chosen from a sweep on GastroPath and transferring it "
            "to another centre unmeasured would assert a calibration nobody made, "
            "while pHash single-linkage was measured and rejected on this project "
            "for chaining. Zero-shot evaluation is unaffected (the whole set is "
            "test); anything fine-tuned on an external split may be flattered by "
            "within-procedure similarity, and that is a stated limitation."),
        "datasets": {},
    }
    for name in datasets:
        scan = scan_classes(name)
        counts = {k: len(v["files"]) for k, v in scan.items()}
        rows = mapping_rows(name, counts)
        payload["datasets"][name] = {
            "root": rel_path(resolve_root(name)),
            "notes": list(DATASET_NOTES[name]),
            "n_folders": len(counts),
            "n_images_on_disk": int(sum(counts.values())),
            "n_images_mapped": int(sum(v for k, v in counts.items()
                                       if k in LABEL_MAP[name])),
            "n_classes_evaluable": len(set(LABEL_MAP[name].values())),
            "per_external_class": counts,
            "mapping": dict(LABEL_MAP[name]),
            "rationale": dict(RATIONALE[name]),
            "exclusions": dict(EXCLUSIONS[name]),
            "coverage": coverage(name, counts),
            "verification": verify_dataset(name),
            "table_problems": check_mapping_rows(rows),
        }
    return payload


# --------------------------------------------------------------------------
# 5. the manifest
# --------------------------------------------------------------------------

_QUALITY_MODULE = None


def quality_module():
    """
    Codes/preprocess/confound_probe.py, imported by path.

    The six acquisition descriptors have exactly one definition in this project
    and it lives there (PLAN.md 3.7).  Re-typing them here would let the external
    confound floor drift from the 0.5137 figure it exists to be compared against.
    preprocess/ is not on sys.path and is not a package, hence importlib rather
    than an import statement - the same device build_manifest.py uses to reuse
    duplicate_data.py.
    """
    global _QUALITY_MODULE
    if _QUALITY_MODULE is None:
        path = PROJECT_ROOT / "Codes" / "preprocess" / "confound_probe.py"
        spec = importlib.util.spec_from_file_location("confound_probe", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("confound_probe", mod)
        spec.loader.exec_module(mod)
        _QUALITY_MODULE = mod
    return _QUALITY_MODULE


def build_manifest(dataset: str, limit_per_class: int | None = None,
                   progress=print) -> pd.DataFrame:
    """
    One row per MAPPED image: identity, geometry, duplicate group and the six
    quality descriptors.  MANIFEST_COLUMNS, in that order.

    Excluded folders are not walked.  They are fully accounted for by row and by
    count in T6_label_mapping.csv, and decoding 4,617 GastroVision images we have
    already decided not to score would buy nothing.

    limit_per_class truncates each folder - for smoke tests only.  The caller is
    responsible for not writing a truncated manifest over a full one.
    """
    _check_dataset(dataset)
    root = resolve_root(dataset)
    mapped = LABEL_MAP[dataset]
    scan = scan_classes(dataset, root)
    qm = quality_module().quality_metrics

    rows = []
    for name in sorted(mapped):
        if name not in scan:
            raise FileNotFoundError(
                f"{dataset}: mapped folder {name!r} is not on disk under {root} "
                "- the mapping and the download disagree")
        files = scan[name]["files"]
        if limit_per_class is not None:
            files = files[:int(limit_per_class)]
        our = mapped[name]
        for i, rel in enumerate(files, 1):
            with Image.open(root / rel) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            rec = {
                "relpath": rel,
                "external_class": name,
                "cls": our,
                "label": CLASS_TO_IDX[our],
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                # Same definition as duplicate_data.image_hashes' pixel_sha1
                # (sha1 over decoded RGB bytes), so an external dup_group means
                # what dup_group means in the GastroPath manifest.
                "pixel_sha1": hashlib.sha1(arr.tobytes()).hexdigest(),
            }
            rec.update(qm(arr))
            rows.append(rec)
            if progress and (i % 500 == 0 or i == len(files)):
                progress(f"    {name}: {i}/{len(files)}")

    df = pd.DataFrame(rows)
    df["dup_group"] = _dense_groups(df["pixel_sha1"].tolist())
    return df[list(MANIFEST_COLUMNS)]


def _dense_groups(keys) -> np.ndarray:
    """0..k-1 group ids in first-appearance order - readable and stable."""
    remap, out = {}, np.empty(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        if k not in remap:
            remap[k] = len(remap)
        out[i] = remap[k]
    return out


def manifest_path(dataset: str, suffix: str = "") -> Path:
    _check_dataset(dataset)
    return EXTERNAL_DIR / f"{dataset}{suffix}_manifest.csv"


def splits_path(dataset: str, suffix: str = "") -> Path:
    _check_dataset(dataset)
    return EXTERNAL_DIR / f"{dataset}{suffix}_splits.csv"


def read_manifest(dataset: str, path=None) -> pd.DataFrame:
    path = Path(path) if path is not None else manifest_path(dataset)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run Codes/scripts/build_external_manifests.py")
    df = pd.read_csv(path)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks column(s) {missing}")
    df["label"] = df["label"].astype(np.int64)
    df["dup_group"] = df["dup_group"].astype(np.int64)
    return df


# --------------------------------------------------------------------------
# 6. splits for the fine-tuning experiments
# --------------------------------------------------------------------------

def build_external_splits(manifest: pd.DataFrame, seed: int = SPLIT_SEED,
                          n_folds: int = 5) -> pd.DataFrame:
    """
    A 60/20/20 train/val/test split, stratified on our label and grouped on
    dup_group.  EXT_SPLIT_COLUMNS.

    Built as one StratifiedGroupKFold pass with fold 0 taken as test and fold 1
    as val, which is the same machinery data/splits.py uses for the main dataset
    and therefore has the same guarantee: an exact-duplicate group is wholly
    inside one of the three sets.

    Read the module docstring before using this for anything but fine-tuning.
    dup_group here is EXACT duplicates only - it is a much weaker leakage control
    than the DINOv2 pseudo-groups the main dataset uses, and two frames of the
    same lesion seconds apart will land in different splits.
    """
    labels = manifest["label"].to_numpy(dtype=np.int64)
    groups = manifest["dup_group"].to_numpy(dtype=np.int64)

    per_class_groups = pd.DataFrame({"label": labels, "group": groups}) \
        .groupby("label")["group"].nunique()
    thin = per_class_groups[per_class_groups < n_folds]
    if len(thin):
        raise ValueError(
            f"class(es) {thin.index.tolist()} have fewer than {n_folds} distinct "
            "dup_groups, so a grouped stratified split cannot be built. This "
            "usually means the manifest was built with --limit-per-class.")

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(manifest), -1, dtype=np.int64)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros((len(manifest), 1)),
                                            labels, groups)):
        fold[idx] = k
    if (fold < 0).any():
        raise RuntimeError("StratifiedGroupKFold left rows unassigned")

    split = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
    out = manifest[["relpath", "external_class", "cls", "label", "dup_group"]].copy()
    out["split"] = split
    return out[list(EXT_SPLIT_COLUMNS)]


def verify_external_splits(df: pd.DataFrame) -> dict:
    """Report the invariants, raising with all violations rather than the first."""
    problems = []
    if tuple(df.columns) != EXT_SPLIT_COLUMNS:
        problems.append(f"columns {tuple(df.columns)} != {EXT_SPLIT_COLUMNS}")
    if df["relpath"].duplicated().any():
        problems.append("duplicate relpath rows")

    sets = {s: set(sub["dup_group"]) for s, sub in df.groupby("split")}
    overlaps = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = sets.get(a, set()) & sets.get(b, set())
        overlaps[f"{a}_{b}"] = int(len(shared))
        if shared:
            problems.append(f"{len(shared)} dup_group(s) shared between {a} and {b}")

    report = {
        "n": int(len(df)),
        "n_dup_groups": int(df["dup_group"].nunique()),
        "n_exact_duplicate_images": int(len(df) - df["dup_group"].nunique()),
        "per_split": {},
        "dup_group_overlap": overlaps,
    }
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        counts = [int((sub["label"] == i).sum()) for i in range(len(CLASS_NAMES))]
        report["per_split"][s] = {
            "n": int(len(sub)),
            "counts": {c: n for c, n in zip(CLASS_NAMES, counts)},
        }
        present = {c for c, n in zip(CLASS_NAMES, counts) if n}
        expected = set(df["cls"].unique())
        if present != expected:
            problems.append(f"{s} is missing class(es) {sorted(expected - present)}")
    if problems:
        raise AssertionError("EXTERNAL SPLIT VERIFICATION FAILED:\n  - "
                             + "\n  - ".join(problems))
    return report


# --------------------------------------------------------------------------
# 7. the torch Dataset
# --------------------------------------------------------------------------

def pad_to_square(rgb: np.ndarray) -> np.ndarray:
    """
    Centre the frame on a square black canvas.

    Black because that is the colour of GastroPath's own letterbox, so a padded
    external frame has the geometry the model was trained on; stretching a 768x576
    frame to a square instead would deform the aperture into a shape that appears
    in no training image.
    """
    h, w = rgb.shape[:2]
    if h == w:
        return rgb
    side = max(h, w)
    out = np.zeros((side, side, rgb.shape[2]), dtype=rgb.dtype)
    top, left = (side - h) // 2, (side - w) // 2
    out[top:top + h, left:left + w] = rgb
    return out


class ExternalDataset(Dataset):
    """
    One external split, yielding exactly what data.dataset.GastroDataset yields:

        (image float32 (3, H, W) ImageNet-normalised, label int64, index int64)

    so the existing eval path needs no special case.  Row order is the frame's
    order, which is the manifest's order, so position == index == the row a
    prediction lands on in probs.npy.

    The transform is built here rather than passed in, because the one mistake
    worth engineering against is evaluating an external set through a training
    pipeline: augment defaults to "none" and the caller has to ask for anything
    else by name.  geometry is "pad" (default) or "stretch" - see pad_to_square.
    """

    def __init__(self, frame, root, img_size: int = 224, augment: str = "none",
                 geometry: str = "pad"):
        if augment not in AUGMENT_MODES:
            raise ValueError(f"augment must be one of {AUGMENT_MODES}, got {augment!r}")
        if geometry not in GEOMETRIES:
            raise ValueError(f"geometry must be one of {GEOMETRIES}, got {geometry!r}")
        self.relpaths = [str(p) for p in frame["relpath"].tolist()]
        self.labels = frame["label"].to_numpy(dtype=np.int64)
        self.image_root = Path(root)
        self.img_size = int(img_size)
        self.augment = augment
        self.geometry = geometry
        self.transform = build_transform(augment, self.img_size)
        if len(self.relpaths) != len(self.labels):
            raise ValueError("relpath/label length mismatch in external frame")

    def __len__(self) -> int:
        return len(self.relpaths)

    def path_of(self, i: int) -> Path:
        return self.image_root / self.relpaths[i]

    def set_augmentation_seed(self, seed: int) -> None:
        """Reseed the albumentations RNGs - called per DataLoader worker."""
        setter = getattr(self.transform, "set_random_seed", None)
        if setter is not None:
            setter(int(seed) % (2 ** 31))

    def describe(self) -> dict:
        """Every preprocessing choice, for config snapshots and T6 provenance."""
        return {
            "n": len(self), "image_root": rel_path(self.image_root),
            "img_size": self.img_size, "augment": self.augment,
            "geometry": self.geometry,
            "transform": describe_transform(self.transform),
        }

    def __getitem__(self, i: int):
        path = self.path_of(i)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(
                f"cannot read image {path!s} (relpath {self.relpaths[i]!r} under "
                f"root {self.image_root!s})")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.geometry == "pad":
            rgb = pad_to_square(rgb)
        image = self.transform(image=rgb)["image"]
        return (image,
                torch.tensor(int(self.labels[i]), dtype=torch.int64),
                torch.tensor(int(i), dtype=torch.int64))


def build_external_loader(dataset: str, split: str | None = None, *,
                          img_size: int = 224, batch_size: int = 32,
                          num_workers: int = 8, augment: str = "none",
                          geometry: str = "pad", manifest=None):
    """
    (loader, meta) for one external set.  shuffle=False always.

    split=None uses the whole manifest, which is the zero-shot case and the
    primary use of these datasets; pass "train"/"val"/"test" only for the
    fine-tuning experiments, and read build_external_splits' caveats first.

    meta mirrors the keys data.dataset.build_loaders puts in its meta, so a
    caller written against the GastroPath loader keeps working.
    """
    _check_dataset(dataset)
    frame = read_manifest(dataset) if manifest is None else manifest.copy()
    if split is not None:
        sp = pd.read_csv(splits_path(dataset))
        keep = set(sp.loc[sp["split"] == split, "relpath"])
        if not keep:
            raise ValueError(f"{dataset}: no rows with split={split!r}")
        frame = frame[frame["relpath"].isin(keep)].reset_index(drop=True)

    ds = ExternalDataset(frame, resolve_root(dataset), img_size=img_size,
                         augment=augment, geometry=geometry)
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False,
                        drop_last=False, num_workers=max(0, int(num_workers)),
                        pin_memory=torch.cuda.is_available())

    counts = {k: len(v["files"]) for k, v in scan_classes(dataset).items()}
    meta = {
        "dataset": dataset,
        "split": split or "all",
        "class_names": list(CLASS_NAMES),
        "n_test": len(ds),
        "test_relpaths": list(ds.relpaths),
        "test_labels": ds.labels.copy(),
        "test_counts": [int((ds.labels == i).sum()) for i in range(len(CLASS_NAMES))],
        "coverage": coverage(dataset, counts),
        "n_classes_evaluable": len(set(LABEL_MAP[dataset].values())),
        "notes": list(DATASET_NOTES[dataset]),
        "preprocess": ds.describe(),
    }
    return loader, meta


__all__ = [
    "DATASET_NAMES", "ROOT_CANDIDATES", "MANIFEST_COLUMNS", "EXT_SPLIT_COLUMNS",
    "T6_COLUMNS", "GEOMETRIES", "NOTE_PREFIX", "EXTERNAL_DIR",
    "LABEL_MAPPING_JSON", "T6_MAPPING_CSV",
    "LABEL_MAP", "RATIONALE", "EXCLUSIONS", "DATASET_NOTES", "RECORDED_COUNTS",
    "RECORDED_TOTALS", "MAPPING_PRINCIPLE",
    "mapping_for", "rel_path", "resolve_root", "scan_classes", "verify_dataset",
    "mapping_rows", "check_mapping_rows", "mapping_table", "coverage",
    "mapping_report", "quality_module", "build_manifest", "manifest_path",
    "splits_path", "read_manifest", "build_external_splits",
    "verify_external_splits", "pad_to_square", "ExternalDataset",
    "build_external_loader",
]
