"""
R7b / T11 - the attribution grid on an EXTERNAL dataset, plus the
deletion/insertion faithfulness test that turns the picture into a measurement.

Two things this adds to Codes/src/viz/xai.py, which it imports rather than
duplicates:

1. THE GRID ON EXTERNAL DATA. Same five columns (original | Grad-CAM |
   Grad-CAM++ | SHAP | LIME), same one-confidently-correct-example-per-class
   logic, but the images come from GastroVision through the label
   mapping in Codes/src/data/external.py. Attribution on the training
   distribution can only show the model is self-consistent; the interesting
   question is whether it looks at the same tissue when the scope, the centre and
   the colour pipeline all change.

2. DELETION / INSERTION FAITHFULNESS. A map that "looks like it is on the lesion"
   is an opinion. Occluding the highest-attribution regions first and watching how
   fast the true-class probability falls is a measurement, and it produces a
   ranking: if LIME's deletion curve drops twice as fast as Grad-CAM's, LIME is
   the explanation to quote for this model. Both directions are reported because
   each has a known bias - deletion rewards maps that punch out-of-distribution
   holes, insertion rewards maps that happen to cover one self-sufficient patch -
   so a method that wins on both is the one to trust.

   A RANDOM attribution map goes through the identical pipeline as a control.
   Deletion AUC is not interpretable on its own: enough occlusion destroys any
   prediction, so every method scores "well" against nothing. A method that
   cannot beat random is not explaining anything, and that result is worth more
   than a pretty figure.

3. WHERE THE MASS LANDS. Per method, the share of |attribution| falling on the
   black scope surround, divided by the share a uniform map would put there.
   This is the number PLAN.md 3.7 asks for: the border is the purest acquisition
   cue in the frame, so a ratio above 1 says the method is pointing at the
   apparatus. It separates the four methods sharply on both external sets.

WHAT THIS CANNOT SHOW. This project measured that a Random Forest on six
low-level acquisition descriptors alone reaches 0.5137 grouped accuracy on
GastroPath. Faithfulness bounds how much of the decision the highlighted region
carries; it does NOT establish that the region is pathology rather than an
acquisition cue that co-locates with it. Every artifact this script writes carries
that sentence so it cannot be dropped between here and the paper.

    python Codes/src/viz/xai_external.py --dataset gastrovision

SMOKE TEST, NOT A RESULT. The outputs currently in Outputs/ came from cheap runs
- 2 GastroVision classes at 6 occlusion steps and 120 LIME samples, fold 0 only,
2 images. They exercise
every path but they are not the paper's numbers, and at that n the LIME row in
particular moves. Each run decides this for itself: the smoke_test and
smoke_test_reason columns are written into the CSVs, into the meta JSON and into
the figure title, so a cheap run can never be mistaken for a real one. A
publishable run needs the default settings, all mappable classes, and enough
images for the per-method spread to mean something.

Outputs (the numbers are merged idempotently, keyed by dataset/variant/fold, so
running both datasets accumulates rather than clobbers):
    Outputs/tables/T11_xai_faithfulness.csv            per-method summary
    Outputs/tables/T11_xai_faithfulness_per_image.csv  per-image rows
    Outputs/tables/T11_xai_faithfulness_meta.json      every decision made
    Outputs/tables/T11_xai_external_mapping_<ds>.csv   the label mapping, audited
    Outputs/figures/results/R7b_xai_external_<ds>.png  the grid
    Outputs/figures/results/R7c_faithfulness_<ds>.png  the curves
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from analysis.metrics import compute_all  # noqa: E402
from contracts import CLASS_NAMES, NUM_CLASSES, PROJECT_ROOT, RUNS_DIR  # noqa: E402
from viz.xai import (IMAGENET_MEAN, IMAGENET_STD, cam_maps, lime_map,  # noqa: E402
                     load_image, load_run_model, overlay, shap_map,
                     swin_target_layer)

METHODS = ("Grad-CAM", "Grad-CAM++", "SHAP", "LIME")
RANDOM = "Random"
IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")

# Root candidates per dataset, first existing wins. Both mirrors nest the class
# folders one level deeper than the published layout, so this records where the
# files actually are rather than where the download log said they would be.
EXTERNAL_ROOTS = {
    "gastrovision": ("Data/external/gastrovision/dataset/Gastrovision",
                     "Data/external/gastrovision/dataset"),
}

# Used only when Codes/src/data/external.py cannot supply a mapping. That module
# owns the T6 mapping; this table exists so the figure is producible before it
# lands, and every artifact records which of the two was used.
FALLBACK_MAPS = {
    "gastrovision": {
        "Colorectal cancer": "Cancer",
        "Esophagitis": "Gerd",
        "Gastroesophageal_junction_normal z-line": "Gerd Normal",
        "Normal esophagus": "Gerd Normal",
        "Colon polyps": "Polyp",
        "Gastric polyps": "Polyp",
        "Normal mucosa and vascular pattern in the large bowel": "Polyp Normal",
    },
}

# Deliberate exclusions. Only the arguable ones are listed; folders that are
# neither mapped nor listed here are reported as "unmapped" with a generic
# reason. A reviewer will attack this table before anything else in the script,
# so each entry says why, not just that.
FALLBACK_EXCLUSIONS = {
    "gastrovision": {
        "Barrett's esophagus":
            "premalignant metaplasia and a complication of CHRONIC reflux; "
            "GastroPath's Gerd class is reflux oesophagitis. Folding Barrett's in "
            "would quietly widen the class, so it is excluded and reported",
        "Erythema":
            "GastroVision does not state the site and most frames are gastric; "
            "mapping to Gerd would assume oesophageal erythema",
        "Esophageal varices":
            "portal hypertension, not reflux (7 images)",
        "Ulcer":
            "aetiology unspecified, straddles Cancer and Gerd (6 images)",
        "Dyed-lifted-polyps":
            "chromoendoscopy - indigo carmine dominates the colour statistics and "
            "GastroPath contains no dyed frames, so this tests dye robustness "
            "rather than lesion transfer",
        "Dyed-resection-margins":
            "chromoendoscopy, same reason as dyed-lifted-polyps",
        "Resected polyps":
            "post-resection tissue: the polyp being classified is gone",
        "Resection margins":
            "post-resection tissue, same reason as resected polyps",
        "Cecum":
            "normal large-bowel LANDMARK view; it would enlarge Polyp Normal but "
            "shift it towards anatomical-landmark recognition",
        "Ileocecal valve":
            "normal large-bowel landmark view, same reason as Cecum",
        "Retroflex rectum":
            "normal large-bowel landmark view, same reason as Cecum",
        "Colon diverticula":
            "large-bowel pathology that is neither polyp nor normal mucosa",
        "Mucosal inflammation large bowel":
            "large-bowel inflammation; GastroPath has no colitis class",
        "Angiectasia":
            "vascular lesion with no GastroPath counterpart",
        "Blood in lumen":
            "a finding, not a diagnosis; no GastroPath counterpart",
        "Normal stomach":
            "GastroPath's normal classes are oesophageal and colonic, not gastric",
        "Pylorus":
            "gastric anatomy GastroPath does not cover",
        "Duodenal bulb":
            "duodenal anatomy GastroPath does not cover",
        "Small bowel_terminal ileum":
            "small-bowel anatomy GastroPath does not cover",
        "Accessory tools":
            "instrument frames carrying no pathology label",
    },
}

DATASET_CAVEATS = {
    "gastrovision": [
        "GastroVision is the cleaner of the two external sets, but it is not "
        "independent: it also draws on Baerum Hospital (Norway), the source of "
        "HyperKvasir, which was used for DAP pretraining. No image-level overlap "
        "has been checked here, so 'cleaner' means 'no dataset known to contain "
        "the pretraining images', not 'unseen centre'.",
        "GastroPath's Cancer class is anatomically heterogeneous (upper- and "
        "lower-GI masses). GastroVision's only malignancy class is Colorectal "
        "cancer, so the Cancer row tests a site-shifted subset of the class.",
        "27 folders on disk, of which the mapping uses a minority; the mapping "
        "CSV lists every folder with its decision and reason.",
    ],
}

INTERPRETATION_GUARDS = [
    "A map on the lesion is not sufficient evidence. A Random Forest on six "
    "low-level acquisition descriptors alone reaches 0.5137 grouped accuracy on "
    "GastroPath, so a model can score well by reading acquisition cues that "
    "co-locate with pathology. Faithfulness bounds how much of the decision the "
    "highlighted region carries; it does not prove the region is pathology.",
    "The CAMs come from Swin stage -2 (14x14) and must stay there. The final "
    "stage is 7x7 and its 32x-upsampled CAM puts a false attention ring on the "
    "letterbox border of every image and every class - evidence in "
    "Outputs/figures/results/cam_layer_check.png. Moving to stage -1 for a "
    "prettier map would assert a border dependence the model does not have.",
    "Occlusion uses the same 14x14 grid the CAMs are computed at by default, so "
    "no method is ranked on interpolation detail it never produced.",
    "Insertion favours SPATIALLY DISPERSED maps. Revealing scattered cells "
    "restores the global colour statistics of the whole frame, while a "
    "concentrated map leaves most of the image blurred, so a map that is right "
    "about a small region can lose to one that is vague about a large one. "
    "Deletion has no such advantage here (the random control's deletion AUC is "
    "the worst of any map), so where the two disagree, deletion is the column to "
    "read and rank_deletion_auc is reported next to the composite rank.",
]


# --------------------------------------------------------------------------
# the label mapping - the part reviewers read first
# --------------------------------------------------------------------------

def normalise_mapping(obj):
    """
    Accept either direction of mapping dict and return {external_class: ours}.

    data/external.py may naturally express this as ours -> [external] (one row per
    paper class) or external -> ours (one row per folder). Guessing wrong would
    silently produce an empty mapping, so the direction is decided by counting how
    many keys versus values are CLASS_NAMES members.
    """
    if not isinstance(obj, dict) or not obj:
        return {}
    ours = set(CLASS_NAMES)
    keys_ours = sum(1 for k in obj if k in ours)
    vals_ours = sum(1 for v in obj.values() if isinstance(v, str) and v in ours)
    out = {}
    if keys_ours > vals_ours:
        for k, v in obj.items():
            if k not in ours:
                continue
            for e in ([v] if isinstance(v, str) else list(v)):
                out[str(e)] = k
    else:
        for k, v in obj.items():
            if isinstance(v, str) and v in ours:
                out[str(k)] = v
    return out


def load_external_mapping(dataset):
    """
    Take the mapping, the per-folder reasons for and against, AND the dataset
    caveats from data.external when it is importable; fall back to the tables
    above otherwise. Returns (mapping, rationale, exclusions, caveats, source).

    They all travel together on purpose. data/external.py owns the T6 mapping,
    and it disagrees with the fallback here - it maps Cecum, Ileocecal valve and
    Retroflex rectum into Polyp Normal and excludes Gastric polyps, where the
    fallback did the opposite. Taking its mapping but keeping local prose would
    produce a figure whose caption contradicts T6 on the same folder, which is the
    first thing a reviewer would find. So the authority is all-or-nothing and the
    provenance string says which one answered.
    """
    local = (dict(FALLBACK_MAPS[dataset]), {},
             dict(FALLBACK_EXCLUSIONS[dataset]),
             list(DATASET_CAVEATS.get(dataset, [])))
    try:
        import data.external as ext
    except Exception as exc:                                       # noqa: BLE001
        return (*local, f"FALLBACK tables in viz/xai_external.py - data.external "
                        f"not importable ({type(exc).__name__}: {exc})")

    mapping, how = {}, ""
    for attr in ("mapping_for", "get_mapping", "class_map", "load_mapping",
                 "build_mapping"):
        fn = getattr(ext, attr, None)
        if callable(fn):
            try:
                mapping = normalise_mapping(fn(dataset))
            except Exception:                                      # noqa: BLE001
                mapping = {}
            if mapping:
                how = f"data.external.{attr}({dataset!r})"
                break
    if not mapping:
        for attr in ("CLASS_MAPS", "MAPPINGS", "EXTERNAL_MAPS", "LABEL_MAP",
                     "CLASS_MAPPING", "MAPS", "EXTERNAL_CLASS_MAP"):
            d = getattr(ext, attr, None)
            if isinstance(d, dict) and dataset in d:
                mapping = normalise_mapping(d[dataset])
                if mapping:
                    how = f"data.external.{attr}[{dataset!r}]"
                    break
    if not mapping:
        return (*local, f"FALLBACK tables in viz/xai_external.py - data.external "
                        f"imported but exposes no mapping for {dataset!r}")

    rationale = getattr(ext, "RATIONALE", {}).get(dataset) or {}
    excl = getattr(ext, "EXCLUSIONS", {}).get(dataset) or local[2]
    notes = (getattr(ext, "DATASET_NOTES", {}).get(dataset)
             or getattr(ext, "DATASET_CAVEATS", {}).get(dataset) or local[3])
    return dict(mapping), dict(rationale), dict(excl), list(notes), how


def resolve_root(dataset):
    for rel in EXTERNAL_ROOTS[dataset]:
        root = PROJECT_ROOT / rel
        if root.is_dir() and any(p.is_dir() for p in root.iterdir()):
            return root
    return None


def list_files(folder):
    out = []
    for pat in IMAGE_PATTERNS:
        out.extend(folder.glob(pat))
    return sorted(set(out))


def audit_mapping(dataset, root, mapping, rationale, excl, caveats, source):
    """
    One row per external folder ON DISK plus one per mapped folder that is NOT on
    disk, with the decision and the reason. This is the machine-readable record of
    every judgement call in the mapping; nothing here may live only in code.

    The reason column is filled for INCLUSIONS as well as exclusions. "Cecum ->
    Polyp Normal" is a judgement about anatomy that a reader is entitled to
    challenge just as much as any exclusion, and a bare arrow does not let them.
    """
    on_disk = sorted(p.name for p in root.iterdir() if p.is_dir())
    rows = []
    for name in on_disk:
        n = len(list_files(root / name))
        if name in mapping:
            rows.append({"external_class": name, "n_images_on_disk": n,
                         "mapped_to": mapping[name], "decision": "mapped",
                         "reason": rationale.get(
                             name, "mapped by the source above, which gave no "
                                   "per-folder rationale")})
        elif name in excl:
            rows.append({"external_class": name, "n_images_on_disk": n,
                         "mapped_to": "", "decision": "excluded",
                         "reason": excl[name]})
        else:
            rows.append({"external_class": name, "n_images_on_disk": n,
                         "mapped_to": "", "decision": "unmapped",
                         "reason": "no counterpart among the five GastroPath "
                                   "classes"})
    for name, ours in mapping.items():
        if name not in on_disk:
            rows.append({"external_class": name, "n_images_on_disk": 0,
                         "mapped_to": ours, "decision": "declared_but_absent",
                         "reason": "named by the mapping source but no such "
                                   "folder on disk - mapping and download "
                                   "disagree"})
    df = pd.DataFrame(rows)
    df.insert(0, "dataset", dataset)
    df["mapping_source"] = source
    # The caveat rides in the file rather than only in the meta JSON. This CSV is
    # the artifact a reviewer opens first, and a 27-to-5 folder mapping is a
    # methodological decision, not a lookup: every folder's fate must be legible.
    df["dataset_caveat"] = " | ".join(caveats)
    return df.sort_values(["decision", "external_class"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# candidate pool and example selection
# --------------------------------------------------------------------------

def predict_paths(model, paths, size, device, batch=32):
    """Softmax probabilities for a list of image paths, in the given order."""
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            xs = [load_image(p.name, p.parent, size)[1]
                  for p in paths[i:i + batch]]
            t = torch.cat(xs).to(device)
            out.append(F.softmax(model(t)["logits"].float(), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_CLASSES), np.float32)


def build_pool(root, mapping, classes, pool_per_class, rng):
    """
    Up to pool_per_class candidate images per PAPER class, drawn from the mapped
    folders. Folder order follows CLASS_NAMES, never the directory listing.
    """
    pool = {}
    for k in classes:
        ours = CLASS_NAMES[k]
        folders = [f for f, tgt in mapping.items() if tgt == ours]
        files = []
        for f in sorted(folders):
            files.extend(list_files(root / f))
        if not files:
            continue
        if len(files) > pool_per_class:
            idx = rng.choice(len(files), size=pool_per_class, replace=False)
            files = [files[i] for i in sorted(idx)]
        pool[k] = files
    return pool


def pick_examples(model, pool, size, device, per_class):
    """
    The most confident CORRECTLY classified external image per class, mirroring
    xai.pick_examples so the internal and external grids answer the same
    question: "when the model is right, is it right for the right reasons?".

    On external data a class may have no correct example at all. That is a result,
    not an error, so the fallback is the image with the highest true-class
    probability and the row is flagged correct=False - the figure then says the
    model got it wrong instead of implying it got it right.
    """
    chosen, probs_all, labels_all = [], [], []
    for k, files in pool.items():
        p = predict_paths(model, files, size, device)
        probs_all.append(p)
        labels_all.append(np.full(len(files), k, dtype=np.int64))
        pred = p.argmax(1)
        ok = np.flatnonzero(pred == k)
        cand = ok if ok.size else np.arange(len(files))
        order = cand[np.argsort(-p[cand, k])][:per_class]
        for i in order:
            chosen.append({"label": k, "path": files[i],
                           "true_prob": float(p[i, k]),
                           "pred": int(pred[i]),
                           "pred_conf": float(p[i].max()),
                           "correct": bool(pred[i] == k),
                           "n_pool": len(files),
                           "n_pool_correct": int(ok.size)})
    probs = np.concatenate(probs_all) if probs_all else None
    labels = np.concatenate(labels_all) if labels_all else None
    return chosen, probs, labels


# --------------------------------------------------------------------------
# faithfulness
# --------------------------------------------------------------------------

def blur_reference(rgb01, sigma):
    """
    The "uninformative" image that occluded cells are replaced with.

    Gaussian blur, not black and not grey, for two reasons measured in this
    project. These frames are letterboxed, so black is a real image region and a
    black patch does not read as an absence. And the acquisition-confound probe
    reaches 0.5137 accuracy from brightness/contrast/saturation alone, so a
    constant-colour patch changes exactly the global statistics that are already
    class-predictive - the probability drop would then partly measure "the image
    got darker" rather than "the lesion was removed". Blur removes local structure
    while leaving the global colour statistics roughly where they were.
    """
    im = Image.fromarray((np.clip(rgb01, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)),
                      dtype=np.float32) / 255.0


def cell_scores(heat, size, grid):
    """Mean attribution inside each grid cell -> (grid, grid)."""
    h = np.asarray(heat, dtype=np.float32)
    if h.shape != (size, size):
        h = np.asarray(Image.fromarray(h).resize((size, size),
                                                 Image.Resampling.BILINEAR),
                       dtype=np.float32)
    cell = max(1, size // grid)
    h = h[:cell * grid, :cell * grid]
    return h.reshape(grid, cell, grid, cell).mean(axis=(1, 3))


def expand_mask(cells, size):
    m = np.repeat(np.repeat(cells.astype(np.float32), size // cells.shape[0], 0),
                  size // cells.shape[1], 1)
    if m.shape[0] < size or m.shape[1] < size:
        m = np.pad(m, ((0, size - m.shape[0]), (0, size - m.shape[1])),
                   mode="edge")
    return m[:size, :size, None]


def probs_of(model, images, target, device, batch=32):
    """True-class probability for a list of HxWx3 float images in [0, 1]."""
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            arr = np.stack(images[i:i + batch])
            x = ((arr - IMAGENET_MEAN) / IMAGENET_STD).transpose(0, 3, 1, 2)
            t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            p = F.softmax(model(t.to(device))["logits"].float(), dim=1)
            out.append(p[:, target].cpu().numpy())
    return np.concatenate(out)


def faithfulness(model, rgb01, heat, target, device, grid, steps, sigma):
    """
    Deletion and insertion curves for one attribution map.

    Deletion replaces the highest-attribution cells first, so a faithful map makes
    the true-class probability collapse early and its AUC is LOW. Insertion is the
    mirror - reveal the highest-attribution cells first over a blurred image - so a
    faithful map makes the probability rise early and its AUC is HIGH. Both are
    reported because each is gameable on its own: deletion rewards maps that punch
    out-of-distribution holes, insertion rewards maps that happen to cover a single
    self-sufficient patch.

    Ranking is on the map as the method returns it. SHAP arrives as |attribution|
    and the CAMs are non-negative, but LIME is signed, and for LIME the signed
    order is the meaningful one: descending means class-supporting regions go
    first and class-opposing regions go last, which is the hypothesis being
    tested. Ranking LIME by magnitude would mix the two.
    """
    size = rgb01.shape[0]
    ref = blur_reference(rgb01, sigma)
    order = np.argsort(-cell_scores(heat, size, grid).ravel())
    fracs = np.linspace(0.0, 1.0, steps + 1)

    deleted, inserted = [], []
    for f in fracs:
        k = int(round(f * order.size))
        flat = np.zeros(order.size, dtype=np.float32)
        flat[order[:k]] = 1.0
        m = expand_mask(flat.reshape(grid, grid), size)
        deleted.append(rgb01 * (1.0 - m) + ref * m)
        inserted.append(ref * (1.0 - m) + rgb01 * m)

    p = probs_of(model, deleted + inserted, target, device)
    d, i = p[:len(fracs)], p[len(fracs):]
    # The two endpoints are the same two images for every method, so they are
    # carried alongside the AUCs: an AUC of 0.66 means nothing until a reader
    # knows the curve started at 0.99 and the blurred floor was 0.15. If the
    # floor is not well below the start, the occlusion was too weak to measure
    # anything and the whole row should be discarded rather than ranked.
    # np.trapz was removed in NumPy 2; np.trapezoid is the current name.
    return {"fracs": fracs, "deletion": d, "insertion": i,
            "deletion_auc": float(np.trapezoid(d, fracs)),
            "insertion_auc": float(np.trapezoid(i, fracs)),
            "p_original": float(d[0]), "p_reference": float(d[-1])}


def random_faithfulness(model, rgb01, target, device, grid, steps, sigma,
                        repeats, rng):
    """
    The control, averaged over `repeats` random maps.

    The random map is drawn at CELL resolution, not pixel resolution. A pixel-wise
    random map averaged into cells concentrates around its mean, so the cell
    ranking would be near-degenerate noise and the control would be
    unrealistically easy to beat. Cell-level noise gives random the same kind of
    spatially coherent ranking the real methods produce.
    """
    curves = []
    for _ in range(max(1, repeats)):
        curves.append(faithfulness(model, rgb01,
                                   rng.random((grid, grid), dtype=np.float32),
                                   target, device, grid, steps, sigma))
    return {"fracs": curves[0]["fracs"],
            "deletion": np.mean([c["deletion"] for c in curves], axis=0),
            "insertion": np.mean([c["insertion"] for c in curves], axis=0),
            "deletion_auc": float(np.mean([c["deletion_auc"] for c in curves])),
            "insertion_auc": float(np.mean([c["insertion_auc"] for c in curves])),
            "p_original": curves[0]["p_original"],
            "p_reference": curves[0]["p_reference"]}


# --------------------------------------------------------------------------
# where the attribution mass lands
# --------------------------------------------------------------------------

def fov_mask(rgb01, thresh=0.06):
    """
    True where the frame carries image, False on the black letterbox surround.

    A fixed darkness threshold rather than a circle fit: GastroVision frames come
    from several scopes and the masked region is octagonal on some and a plain
    letterbox on others, so fitting a shape would be wrong more often than a
    threshold on "this pixel is essentially black".
    """
    return rgb01.max(axis=2) > thresh


def outside_fov_mass(heat, rgb01):
    """
    Fraction of |attribution| falling on the black surround, and the fraction of
    pixels that surround occupies.

    This is the number PLAN.md section 3.7 asks for. The confound argument is that
    the model may be reading acquisition cues rather than tissue, and the scope
    border is the purest acquisition cue there is: it carries no mucosa at all. If
    a method puts more of its mass outside the field of view than a uniform map
    would, it is pointing at the apparatus. Returning both values keeps the
    comparison honest - 0.18 outside is damning on a frame that is 5 % border and
    unremarkable on one that is 30 % border.
    """
    if heat is None:
        return np.nan, np.nan
    h = np.asarray(heat, dtype=np.float32)
    size = rgb01.shape[0]
    if h.shape != rgb01.shape[:2]:
        h = np.asarray(Image.fromarray(h).resize((size, size),
                                                 Image.Resampling.BILINEAR),
                       dtype=np.float32)
    h = np.abs(h)
    total = float(h.sum())
    inside = fov_mask(rgb01)
    if total <= 0:
        return np.nan, float(1.0 - inside.mean())
    return float(h[~inside].sum() / total), float(1.0 - inside.mean())


def summarise(per_image, n_random_repeats, protocol_note):
    """Per-method summary with the ranking and the comparison against random."""
    rand = per_image[per_image.method == RANDOM]
    ref_del = float(rand.deletion_auc.mean()) if len(rand) else float("nan")
    ref_ins = float(rand.insertion_auc.mean()) if len(rand) else float("nan")
    # cls as well as image: two external folders can hold the same filename, and
    # joining on the filename alone would silently cross-join those rows and
    # inflate the per-image win count against random.
    join_on = ["cls", "image"]

    rows = []
    for name in list(METHODS) + [RANDOM]:
        sub = per_image[per_image.method == name]
        got = sub.dropna(subset=["deletion_auc", "insertion_auc"])
        if not len(sub):
            continue
        n = len(got)
        if n == 0:
            rows.append({"method": name, "n_images": 0,
                         "deletion_auc_mean": np.nan, "deletion_auc_sd": np.nan,
                         "insertion_auc_mean": np.nan, "insertion_auc_sd": np.nan,
                         "insertion_minus_deletion": np.nan,
                         "delta_deletion_vs_random": np.nan,
                         "delta_insertion_vs_random": np.nan,
                         "n_images_better_deletion_than_random": 0,
                         "beats_random": False,
                         "status": "not available: the map could not be computed "
                                   "for any image (see per-image table)"})
            continue
        d, i = float(got.deletion_auc.mean()), float(got.insertion_auc.mean())
        better = np.nan
        if name != RANDOM and len(rand):
            joined = got.merge(rand[join_on + ["deletion_auc"]], on=join_on,
                               suffixes=("", "_rand"))
            better = int((joined.deletion_auc < joined.deletion_auc_rand).sum())
        rows.append({
            "method": name, "n_images": n,
            "deletion_auc_mean": d,
            "deletion_auc_sd": float(got.deletion_auc.std(ddof=1)) if n > 1
                               else np.nan,
            "insertion_auc_mean": i,
            "insertion_auc_sd": float(got.insertion_auc.std(ddof=1)) if n > 1
                                else np.nan,
            "insertion_minus_deletion": i - d,
            # positive = better than random (removes more probability per pixel)
            "delta_deletion_vs_random": ref_del - d,
            "delta_insertion_vs_random": i - ref_ins,
            "n_images_better_deletion_than_random": better,
            "beats_random": bool(d < ref_del and i > ref_ins)
                            if name != RANDOM else False,
            # Attribution mass on the black scope surround, against the mass a
            # uniform map would put there. Above 1.0 means the method points at
            # the apparatus more than chance would.
            "frac_mass_outside_fov": float(got.frac_mass_outside_fov.mean()),
            "frac_pixels_outside_fov": float(got.frac_pixels_outside_fov.mean()),
            "outside_fov_vs_uniform": float(
                got.frac_mass_outside_fov.mean()
                / (got.frac_pixels_outside_fov.mean() or np.nan)),
            "p_original_mean": float(got.p_original.mean()),
            "p_blurred_reference_mean": float(got.p_reference.mean()),
            "status": "ok"})

    df = pd.DataFrame(rows)
    real = df[df.method != RANDOM]
    df["rank_insertion_minus_deletion"] = df.method.map(
        {m: r for r, m in enumerate(
            real.sort_values("insertion_minus_deletion", ascending=False).method,
            start=1)}).astype("Int64")
    # Reported separately because insertion is biased towards spatially dispersed
    # maps (see INTERPRETATION_GUARDS); where the two ranks disagree the paper
    # should quote this one and say so.
    df["rank_deletion_auc"] = df.method.map(
        {m: r for r, m in enumerate(
            real.sort_values("deletion_auc_mean").method, start=1)}).astype("Int64")
    df["n_random_repeats"] = n_random_repeats
    df["note"] = protocol_note
    return df


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

DISPLAY_CLIP_PCT = 99.5


def display_clip(heat, pct=DISPLAY_CLIP_PCT):
    """
    Clip the top tail before colour-mapping. DISPLAY ONLY - never fed to
    faithfulness().

    SHAP's expected-gradient maps are extremely peaked: a handful of pixels hold
    most of the magnitude, so xai.overlay's min-max stretch pushes everything else
    to the bottom of the colour map and the panel renders as flat dark blue with a
    few specks. Clipping at the 99.5th percentile makes the structure visible
    without changing any ranking, because the faithfulness numbers are computed
    from the raw map and cell ordering is invariant to a monotone clip anyway
    (only the ties created at the very top could move, and those cells are already
    ranked first). Recorded in the meta JSON so the figure cannot be mistaken for
    the attribution itself.
    """
    if heat is None:
        return None
    h = np.asarray(heat, dtype=np.float32)
    hi = np.percentile(np.abs(h), pct)
    return np.clip(h, -hi, hi) if hi > 0 else h

def caption(caveats, mapping_source, method_summary, wrap):
    ranked = " > ".join(
        f"{r.method} (del {r.deletion_auc_mean:.3f})"
        for _, r in method_summary[
            (method_summary.method != RANDOM)
            & method_summary.deletion_auc_mean.notna()].sort_values(
                "deletion_auc_mean").iterrows())
    rnd = method_summary[method_summary.method == RANDOM]
    rnd_txt = ("random control not computed" if not len(rnd) else
               f"random control: del {float(rnd.deletion_auc_mean.iloc[0]):.3f} / "
               f"ins {float(rnd.insertion_auc_mean.iloc[0]):.3f}")
    lines = [f"label mapping: {mapping_source}",
             f"faithfulness rank, best deletion AUC first: "
             f"{ranked or 'not available'};  {rnd_txt}"]
    lines += list(caveats)
    lines.append(INTERPRETATION_GUARDS[0])
    return "\n".join(textwrap.fill(f"- {t}", wrap) for t in lines)


def grid_figure(rows, absent, caveats, mapping_source, method_summary, title,
                out):
    """
    The R7b grid. Classes with no mapped folder get a "not available" row with the
    reason spelled out in the figure itself, because a reader must see that
    rather than have to notice a missing row.

    The caption is laid out before the axes, not after. It carries the leakage and
    subset warnings, so it is the one element that must never be clipped or
    overprinted; its height is measured in inches from its own line count and the
    figure grows to fit it.
    """
    order = list(rows) + list(absent)
    ncol = 1 + len(METHODS)
    w = 2.4 * ncol
    cap = caption(caveats, mapping_source, method_summary, int(w * 15))
    cap_in = 0.115 * (cap.count("\n") + 1) + 0.25
    # suptitle does not wrap, and the smoke-test reason can be 200 characters, so
    # it is folded here at roughly the character width of the figure. Each
    # authored line is wrapped independently to keep the intended break points.
    title = "\n".join(textwrap.fill(t, int(w * 10.5)) for t in title.split("\n"))
    title_in = 0.22 * (title.count("\n") + 1) + 0.25
    # A "not available" row is one line of text, so it gets a thin band rather
    # than a full image row; at equal heights a grid with absent classes is
    # mostly blank.
    heights = [0.28 if isinstance(it, str) else 2.55 for it in order]
    h = sum(heights) + cap_in + title_in
    fig, axes = plt.subplots(len(order), ncol, figsize=(w, h),
                             gridspec_kw={"height_ratios": heights})
    axes = np.atleast_2d(axes)

    auc = {r.method: (r.deletion_auc_mean, r.insertion_auc_mean)
           for _, r in method_summary.iterrows()}
    for r, item in enumerate(order):
        if isinstance(item, str):                      # an unavailable class
            for c in range(ncol):
                axes[r, c].axis("off")
            continue
        e, rgb, maps = item
        axes[r, 0].imshow(rgb)
        flag = "" if e["correct"] else f"\nPREDICTED {CLASS_NAMES[e['pred']]}"
        axes[r, 0].set_ylabel(f"{CLASS_NAMES[e['label']]}\n"
                              f"p(true) {e['true_prob']:.2f}{flag}", fontsize=7)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("original", fontsize=9)
        for c, name in enumerate(METHODS, start=1):
            ax = axes[r, c]
            ax.axis("off")
            img = overlay(rgb, display_clip(maps.get(name)),
                          cmap="bwr" if name == "LIME" else "jet",
                          signed=(name == "LIME"))
            if img is None:
                ax.text(0.5, 0.5, "not available\n(method failed)", ha="center",
                        va="center", fontsize=7, color="#888")
            else:
                ax.imshow(img)
            if r == 0:
                d, i = auc.get(name, (np.nan, np.nan))
                ax.set_title(f"{name}\ndel {d:.3f} / ins {i:.3f}", fontsize=8)

    fig.suptitle(title, fontsize=10, y=1 - 0.25 / h)
    fig.tight_layout(rect=[0, cap_in / h, 1, 1 - title_in / h])
    # The unavailable-class lines are added AFTER tight_layout. They are wider
    # than their column, and tight_layout treats a text artist as an axes
    # decoration it must fit, which it cannot - it then warns and gives up on the
    # whole layout. Placing them last keeps them out of that calculation.
    for r, item in enumerate(order):
        if isinstance(item, str):
            axes[r, 0].text(0.0, 0.5, textwrap.fill(item, int(w * 13)),
                            ha="left", va="center", fontsize=8, color="#a33")
    fig.text(0.01, 0.15 / h, cap, fontsize=6.6, va="bottom", ha="left",
             color="#333")
    out.parent.mkdir(parents=True, exist_ok=True)
    # No bbox_inches="tight": the caption space was reserved deliberately above
    # and re-cropping to the drawn content would undo it.
    fig.savefig(out, dpi=140)
    plt.close(fig)


def curve_figure(curves, dataset, method_summary, out):
    """
    Mean deletion and insertion curves. The figure the ranking comes from: a
    method whose curve sits below random on deletion and above random on insertion
    is explaining something, and one that tracks random is not.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in list(METHODS) + [RANDOM]:
        cs = curves.get(name) or []
        if not cs:
            continue
        fr = cs[0]["fracs"]
        style = dict(lw=2.4, ls="--", color="#666") if name == RANDOM else dict(lw=1.8)
        row = method_summary[method_summary.method == name]
        d = float(row.deletion_auc_mean.iloc[0]) if len(row) else np.nan
        i = float(row.insertion_auc_mean.iloc[0]) if len(row) else np.nan
        axes[0].plot(fr, np.mean([c["deletion"] for c in cs], axis=0),
                     label=f"{name}  AUC {d:.3f}", **style)
        axes[1].plot(fr, np.mean([c["insertion"] for c in cs], axis=0),
                     label=f"{name}  AUC {i:.3f}", **style)
    axes[0].set_title("deletion - occlude highest attribution first\n"
                      "(steeper and lower AUC is better)", fontsize=9)
    axes[1].set_title("insertion - reveal highest attribution first\n"
                      "(steeper and higher AUC is better)", fontsize=9)
    for ax, xl in zip(axes, ("fraction of image occluded",
                             "fraction of image revealed")):
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel("mean p(true class)", fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle(f"T11  attribution faithfulness on {dataset} "
                 f"(n={int(method_summary.n_images.max())} images, "
                 f"occluded regions replaced by a blurred copy)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# idempotent artifact writes
# --------------------------------------------------------------------------

def merge_csv(path, df, keys):
    """Replace the rows for this dataset/variant/fold, keep everything else."""
    if path.exists():
        old = pd.read_csv(path)
        if all(k in old.columns for k in keys):
            mask = np.ones(len(old), dtype=bool)
            for k in keys:
                mask &= old[k].astype(str) == str(df[k].iloc[0])
            old = old[~mask]
        df = pd.concat([old, df], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def merge_json(path, key, payload):
    doc = {}
    if path.exists():
        try:
            doc = json.loads(path.read_text())
        except Exception:                                          # noqa: BLE001
            doc = {}
    doc[key] = payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="gastrovision",
                    choices=sorted(EXTERNAL_ROOTS))
    ap.add_argument("--variant", default="dap_air")
    ap.add_argument("--model", default="gastroair")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42, help="run seed, part of run_id")
    ap.add_argument("--rng-seed", type=int, default=42,
                    help="pool subsampling and the random-attribution control")
    ap.add_argument("--classes", default="",
                    help="comma-separated subset of CLASS_NAMES; default all")
    ap.add_argument("--pool", type=int, default=40,
                    help="candidate images per class to score when choosing the "
                         "example shown")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--grid", type=int, default=14,
                    help="occlusion grid; 14 matches the Swin stage -2 CAM")
    ap.add_argument("--steps", type=int, default=14,
                    help="occlusion steps per curve")
    ap.add_argument("--blur-sigma", type=float, default=12.0)
    ap.add_argument("--random-repeats", type=int, default=3)
    ap.add_argument("--lime-samples", type=int, default=600)
    ap.add_argument("--fig-dir", type=Path,
                    default=PROJECT_ROOT / "Outputs" / "figures" / "results")
    ap.add_argument("--tables-dir", type=Path,
                    default=PROJECT_ROOT / "Outputs" / "tables")
    args = ap.parse_args()

    run_id = (f"{args.model}__{args.variant}__gastropath"
              f"__f{args.fold}__s{args.seed}")
    run_dir = RUNS_DIR / run_id
    if not (run_dir / "checkpoint.pt").exists():
        print(f"error: no checkpoint at {run_dir}", file=sys.stderr)
        return 1
    root = resolve_root(args.dataset)
    if root is None:
        print(f"error: no {args.dataset} class folders under "
              f"{[str(p) for p in EXTERNAL_ROOTS[args.dataset]]}", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"XAI on {args.dataset} for {run_id} ({device})")
    print(f"  root: {root.relative_to(PROJECT_ROOT)}")

    mapping, rationale, exclusions, caveats, mapping_source = \
        load_external_mapping(args.dataset)
    print(f"  mapping source: {mapping_source}")
    audit = audit_mapping(args.dataset, root, mapping, rationale, exclusions,
                          caveats, mapping_source)
    map_csv = args.tables_dir / f"T11_xai_external_mapping_{args.dataset}.csv"
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(map_csv, index=False)
    counts = audit.decision.value_counts().to_dict()
    print(f"  folders: {counts} -> {map_csv.name}")
    for _, r in audit[audit.decision == "declared_but_absent"].iterrows():
        print(f"  WARNING mapped folder not on disk: {r.external_class!r}")

    mapped_classes = [k for k, c in enumerate(CLASS_NAMES)
                      if c in set(mapping.values())]
    absent_classes = [k for k in range(NUM_CLASSES) if k not in mapped_classes]
    wanted = ([CLASS_NAMES.index(c.strip()) for c in args.classes.split(",")
               if c.strip()] if args.classes else mapped_classes)
    classes = [k for k in mapped_classes if k in wanted]
    print(f"  classes mapped: {[CLASS_NAMES[k] for k in classes]}")
    if absent_classes:
        print(f"  classes NOT available: "
              f"{[CLASS_NAMES[k] for k in absent_classes]}")

    model, cfg = load_run_model(run_dir, device)
    size = cfg.img_size
    layer, _ = swin_target_layer(model)          # stage -2; see xai.py for why
    rng = np.random.default_rng(args.rng_seed)

    pool = build_pool(root, mapping, classes, args.pool, rng)
    examples, pool_probs, pool_labels = pick_examples(model, pool, size, device,
                                                      args.per_class)
    if not examples:
        print("error: no usable external images for the requested classes",
              file=sys.stderr)
        return 1

    # Context for how representative the chosen examples are. compute_all is the
    # only place metrics are computed in this project; this is the subsampled
    # example-selection pool, NOT the T6 external-validation result.
    pool_metrics = {}
    if pool_probs is not None and len(pool_probs):
        m = compute_all(pool_probs, pool_labels)
        n_present = int(len(np.unique(pool_labels)))
        pool_metrics = {
            "n": int(len(pool_probs)),
            "n_classes_present": n_present,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "recall_per_present_class": {
                CLASS_NAMES[k]: m[f"recall_{k}"]
                for k in sorted(set(int(v) for v in pool_labels))},
            "caveat": "example-selection pool only: subsampled, mapped classes "
                      "only, one fold. NOT the external-validation result (that "
                      "is T6)."}
        if n_present < NUM_CLASSES:
            # compute_all macro-averages over all five slots by contract, so with
            # two classes in the pool the macro-F1 is roughly 2/5 of a real score.
            # Left in place rather than recomputed - the contract says metrics are
            # never reimplemented locally - but labelled so it cannot be quoted.
            pool_metrics["macro_f1_caveat"] = (
                f"macro-F1 averages over all {NUM_CLASSES} CLASS_NAMES slots but "
                f"only {n_present} are present in this pool, so it is bounded "
                f"above by ~{n_present}/{NUM_CLASSES} and is not comparable to "
                f"any macro-F1 elsewhere in the paper. Read accuracy and the "
                f"per-class recalls instead.")
        print(f"  pool: n={pool_metrics['n']} acc={m['accuracy']:.4f} "
              f"({n_present}/{NUM_CLASSES} classes present; macro-F1 not "
              f"comparable, see meta JSON)")

    # SHAP background: real frames from this dataset, never zeros - a zero
    # background means "compared to black", and on letterboxed frames black is a
    # real image region, so the attribution would credit the padding.
    bg = torch.cat([load_image(e["path"].name, e["path"].parent, size)[1]
                    for e in examples[:min(5, len(examples))]])

    rows, per_image, curves = [], [], {m: [] for m in list(METHODS) + [RANDOM]}
    for n_done, e in enumerate(examples):
        print(f"  {CLASS_NAMES[e['label']]:<13} {e['path'].name} "
              f"p(true)={e['true_prob']:.3f} "
              f"{'correct' if e['correct'] else 'MISCLASSIFIED'}")
        # SHAP's expected gradients and LIME's superpixel sampling are both
        # stochastic and neither takes a seed through the xai.py signatures, so
        # they draw from the global RNGs. Unseeded, two runs of this script
        # disagreed by 0.24 deletion AUC on the same image, which is larger than
        # the gap between two methods - the published ranking would then depend on
        # when it was run. Reseeding per image (not once) also keeps a row's
        # numbers independent of how many classes were requested before it.
        np.random.seed(args.rng_seed + n_done)
        torch.manual_seed(args.rng_seed + n_done)
        rgb, x = load_image(e["path"].name, e["path"].parent, size)
        maps = cam_maps(model, x, e["label"], device)
        maps["SHAP"] = shap_map(model, x, e["label"], bg, device)
        maps["LIME"] = lime_map(model, rgb, e["label"], device,
                                args.lime_samples)
        rows.append((e, rgb, maps))

        base = {"dataset": args.dataset, "variant": args.variant,
                "fold": args.fold, "run_id": run_id,
                "cls": CLASS_NAMES[e["label"]],
                "external_class": e["path"].parent.name,
                "image": e["path"].name,
                "predicted": CLASS_NAMES[e["pred"]],
                "true_class_prob": e["true_prob"], "correct": e["correct"]}
        def row_for(name, r, heat, status):
            out_mass, out_px = outside_fov_mass(heat, rgb)
            return {**base, "method": name,
                    "deletion_auc": r["deletion_auc"],
                    "insertion_auc": r["insertion_auc"],
                    "insertion_minus_deletion": r["insertion_auc"]
                                                - r["deletion_auc"],
                    "p_original": r["p_original"],
                    "p_reference": r["p_reference"],
                    "frac_mass_outside_fov": out_mass,
                    "frac_pixels_outside_fov": out_px,
                    "status": status}

        for name in METHODS:
            h = maps.get(name)
            if h is None:
                per_image.append({**base, "method": name,
                                  "deletion_auc": np.nan,
                                  "insertion_auc": np.nan,
                                  "insertion_minus_deletion": np.nan,
                                  "status": "not available: the attribution map "
                                            "could not be computed"})
                continue
            r = faithfulness(model, rgb, h, e["label"], device, args.grid,
                             args.steps, args.blur_sigma)
            curves[name].append(r)
            per_image.append(row_for(name, r, h, "ok"))
            print(f"      {name:<11} del {r['deletion_auc']:.4f}  "
                  f"ins {r['insertion_auc']:.4f}")
        r = random_faithfulness(model, rgb, e["label"], device, args.grid,
                                args.steps, args.blur_sigma,
                                args.random_repeats, rng)
        curves[RANDOM].append(r)
        # The control's own map is uniform noise over the whole frame, so its
        # outside-FOV mass is just the border's pixel share - which is exactly the
        # "what a uniform map would do" reference the real methods are read against.
        per_image.append(row_for(RANDOM, r, np.ones(rgb.shape[:2], np.float32),
                                 f"control, mean of {args.random_repeats} "
                                 f"random maps"))
        print(f"      {RANDOM:<11} del {r['deletion_auc']:.4f}  "
              f"ins {r['insertion_auc']:.4f}   <- control")

    per_image = pd.DataFrame(per_image)
    n_img = per_image.image.nunique()

    # Decided BEFORE the tables are written, so the smoke flag travels in the CSV
    # rows themselves. A cheap run and a real one produce the same filenames, and
    # the difference has to be visible to whoever opens the table next rather than
    # only to whoever launched it.
    smoke_reasons = []
    if args.steps < 10:
        smoke_reasons.append(f"only {args.steps} occlusion steps")
    if args.pool < 40:
        smoke_reasons.append(f"candidate pool of {args.pool} per class")
    if len(classes) < len(mapped_classes):
        smoke_reasons.append(f"{len(classes)} of {len(mapped_classes)} mappable "
                             f"classes")
    if args.lime_samples < 400:
        smoke_reasons.append(f"{args.lime_samples} LIME samples, at which the "
                             f"LIME row is unstable - it moved 0.24 deletion AUC "
                             f"between seeds during development")
    if n_img < 5:
        smoke_reasons.append(f"{n_img} images in total")

    protocol_note = (
        f"grid {args.grid}x{args.grid}, {args.steps} steps, occluded cells "
        f"replaced by a Gaussian blur (sigma={args.blur_sigma}); n={n_img} "
        f"images, so the sd is descriptive only - a paired test at this n has no "
        f"power (Wilcoxon at n=5 cannot go below p=0.0625), which is why the "
        f"random control is reported as a per-image win count instead of a p")
    summary = summarise(per_image, args.random_repeats, protocol_note)
    summary.insert(0, "dataset", args.dataset)
    summary.insert(1, "variant", args.variant)
    summary.insert(2, "fold", args.fold)
    summary["dataset_caveat"] = " | ".join(caveats)
    summary["smoke_test"] = bool(smoke_reasons)
    summary["smoke_test_reason"] = ("; ".join(smoke_reasons) if smoke_reasons
                                    else "full settings")
    per_image["smoke_test"] = bool(smoke_reasons)

    print(f"\n{'method':<12}{'del AUC':>10}{'ins AUC':>10}{'ins-del':>10}"
          f"{'vs random':>11}{'rank_del':>10}{'border x':>10}")
    for _, r in summary.iterrows():
        vs = ("control" if r.method == RANDOM
              else f"{r.delta_deletion_vs_random:+.3f}"
              if np.isfinite(r.delta_deletion_vs_random) else "n/a")
        rk = "" if pd.isna(r.rank_deletion_auc) else str(int(r.rank_deletion_auc))
        print(f"{r.method:<12}{r.deletion_auc_mean:>10.4f}"
              f"{r.insertion_auc_mean:>10.4f}"
              f"{r.insertion_minus_deletion:>10.4f}{vs:>11}{rk:>10}"
              f"{r.outside_fov_vs_uniform:>10.2f}")
    print(f"  curves run from p(true)={summary.p_original_mean.max():.3f} on the "
          f"original to {summary.p_blurred_reference_mean.max():.3f} on the fully "
          f"blurred frame")
    print("  border x = attribution mass on the black scope surround / the mass a "
          "uniform map would put there; >1 means the method points at the "
          "apparatus")
    beat = summary[(summary.method != RANDOM) & summary.beats_random]
    print(f"  beat the random control on BOTH curves: "
          f"{list(beat.method) or 'none - no method here is explaining more '
                                   'than a random ranking'}")

    if smoke_reasons:
        print(f"  SMOKE TEST, do not quote: {'; '.join(smoke_reasons)}")

    keys = ["dataset", "variant", "fold"]
    merge_csv(args.tables_dir / "T11_xai_faithfulness.csv", summary, keys)
    merge_csv(args.tables_dir / "T11_xai_faithfulness_per_image.csv",
              per_image, keys)

    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id, "dataset": args.dataset,
        "root": str(root.relative_to(PROJECT_ROOT)),
        "device": device, "argv": sys.argv[1:],
        "smoke_test": bool(smoke_reasons),
        "smoke_test_reason": ("; ".join(smoke_reasons) if smoke_reasons else
                              "full settings"),
        "mapping_source": mapping_source,
        "mapping": {c: sorted(f for f, t in mapping.items() if t == c)
                    for c in CLASS_NAMES},
        "classes_used": [CLASS_NAMES[k] for k in classes],
        "classes_not_available": {
            CLASS_NAMES[k]: f"no {args.dataset} folder maps to it"
            for k in absent_classes},
        "mapping_audit_csv": map_csv.name,
        "occlusion_protocol": {
            "grid": args.grid, "steps": args.steps,
            "cell_px": size // args.grid,
            "reference_image": f"Gaussian blur sigma={args.blur_sigma} of the "
                               f"same frame",
            "reference_reason": "black or grey would change the global "
                                "brightness/contrast/saturation statistics that "
                                "the 0.5137 acquisition probe already shows to "
                                "be class-predictive, and black is a real image "
                                "region on letterboxed frames",
            "ranking": {"Grad-CAM": "non-negative map, descending",
                        "Grad-CAM++": "non-negative map, descending",
                        "SHAP": "|attribution| summed over channels, descending",
                        "LIME": "SIGNED superpixel weight, descending, so "
                                "class-supporting regions go first",
                        RANDOM: f"uniform noise at {args.grid}x{args.grid} cell "
                                f"resolution, mean of {args.random_repeats} draws"},
            "rng_seed": args.rng_seed,
            "determinism": "numpy and torch global seeds are set to "
                           "rng_seed + image_index before each image, because "
                           "SHAP's expected gradients and LIME's sampling are "
                           "stochastic; without it the method ranking is not "
                           "reproducible"},
        "cam_target_layer": {"stage": -2, "module": type(layer).__name__,
                             "reason": INTERPRETATION_GUARDS[1]},
        "figure_display_only": (
            f"attribution maps are clipped at the {DISPLAY_CLIP_PCT}th "
            f"percentile of |value| before colour-mapping, because SHAP's map is "
            f"peaked enough that a min-max stretch renders it blank. The "
            f"faithfulness numbers use the unclipped maps."),
        "preprocessing": "square resize to img_size with no aspect-preserving "
                         "letterbox (viz/xai.load_image, reused unchanged). "
                         "External frames are 720x576 to 1920x1072, so they are "
                         "stretched; this is part of the domain shift being "
                         "measured, not a correction applied to it.",
        "pool_metrics": pool_metrics or "not available: no pool was scored",
        "caveats": caveats,
        "exclusion_reason_source": mapping_source,
        "interpretation_guards": INTERPRETATION_GUARDS,
        "per_image_rows": int(len(per_image)),
    }
    merge_json(args.tables_dir / "T11_xai_faithfulness_meta.json",
               f"{args.dataset}__{args.variant}__f{args.fold}", meta)

    absent_txt = [
        f"{CLASS_NAMES[k]}: not available - no {args.dataset} class maps to it"
        for k in absent_classes]
    smoke = " [SMOKE TEST: " + meta["smoke_test_reason"] + "]" if smoke_reasons \
        else ""
    title = (f"R7b  Attribution on {args.dataset} for {args.variant} "
             f"(fold {args.fold}), most confident correct example per mapped "
             f"class{smoke}\n"
             f"jet: high attribution = red.  LIME (bwr): red supports the class, "
             f"blue opposes it.  Column AUCs are means over the rows shown.")
    grid_png = args.fig_dir / f"R7b_xai_external_{args.dataset}.png"
    grid_figure(rows, absent_txt, caveats, mapping_source, summary, title,
                grid_png)
    curve_png = args.fig_dir / f"R7c_faithfulness_{args.dataset}.png"
    curve_figure(curves, args.dataset, summary, curve_png)

    print(f"\nwrote {grid_png}")
    print(f"wrote {curve_png}")
    print(f"wrote {args.tables_dir / 'T11_xai_faithfulness.csv'}")
    print(f"wrote {args.tables_dir / 'T11_xai_faithfulness_per_image.csv'}")
    print(f"wrote {args.tables_dir / 'T11_xai_faithfulness_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
