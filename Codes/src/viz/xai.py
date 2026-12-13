"""
R7 - explainability for the selected model, four methods, one row per class.

Produces a grid: rows are the five classes, columns are
    original | Grad-CAM | Grad-CAM++ | SHAP | LIME

WHY FOUR METHODS AND NOT ONE. They disagree, and the disagreement is the useful
part. Grad-CAM and Grad-CAM++ are gradient-weighted activation maps and share a
failure mode - they highlight whatever the last stage responds to, which on a
letterboxed endoscopy frame can be the scope border. SHAP and LIME are
perturbation-based and answer a different question: which regions, if occluded,
change the prediction. Where all four agree on mucosa, the attribution is
trustworthy. Where the CAMs point at the border and the perturbation methods do
not, the model is probably reading an acquisition artefact - which is exactly the
0.5137 confound this project measured, so the figure is a check on it, not
decoration.

TWO THINGS THAT MATTER FOR SWIN. First, timm's Swin returns (B, H, W, C) rather
than (B, C, H, W), so pytorch_grad_cam needs a reshape_transform or the CAM comes
out transposed nonsense. Second, the target layer must be inside the last stage
BEFORE the final norm; picking the norm itself gives an almost uniform map.

    python Codes/src/viz/xai.py --variant dap_air --fold 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from contracts import (CLASS_NAMES, IMAGE_ROOTS, NUM_CLASSES,  # noqa: E402
                       PROJECT_ROOT, RUNS_DIR, ModelConfig)
from models.factory import build_model  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------
# model / data
# --------------------------------------------------------------------------

def load_run_model(run_dir: Path, device: str):
    """Rebuild the model from the run's frozen config and load its checkpoint."""
    import dataclasses
    import yaml
    cfg_d = yaml.safe_load((run_dir / "config.yaml").read_text())
    m = dict(cfg_d["model"])

    # Every ModelConfig field the config recorded, not a hand-picked subset.
    # Dropping use_class_attention / use_evidential_head silently rebuilds a
    # DIFFERENT architecture from the one that was trained - the missing modules
    # stay randomly initialised and the attribution maps would explain a model
    # that never existed. Caught when a swin_tiny rebuild came back with 15
    # missing weights and AUC 0.5000 on every class.
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    kwargs = {k: v for k, v in m.items() if k in fields and k != "extra"}
    kwargs["pretrained"] = False               # weights come from the checkpoint
    kwargs["extra"] = dict(m.get("extra") or {})
    cfg = ModelConfig(**kwargs)
    # The checkpoint already holds DAP-adapted weights; re-loading the DAP file
    # here would be redundant and would fail if it had moved.
    cfg.extra.pop("dap_checkpoint", None)
    model = build_model(cfg)
    sd = torch.load(run_dir / "checkpoint.pt", map_location="cpu",
                    weights_only=True)
    sd = sd.get("model", sd.get("state_dict", sd))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # AIR's auxiliary head is training-only, so its absence here is expected.
    unexpected = [k for k in unexpected if not k.startswith(("air_", "quality"))]
    print(f"  loaded checkpoint: {len(missing)} missing, {len(unexpected)} "
          f"unexpected (AIR head excluded)")
    if missing:
        raise RuntimeError(
            f"{len(missing)} weight(s) missing - the rebuilt architecture does "
            f"not match the checkpoint, so part of the model is random and any "
            f"attribution from it is meaningless. First: {list(missing)[:3]}")
    return model.to(device).eval(), cfg


def pick_examples(run_dir: Path, n_per_class: int = 1) -> list[dict]:
    """
    One representative test image per class: correctly classified, and the most
    confident such case.

    Confident-and-correct on purpose. An explanation of a misclassification is
    interesting but answers a different question; R12 covers failure cases
    separately. Here the question is "when the model is right, is it right for
    the right reasons?".
    """
    probs = np.load(run_dir / "probs.npy")
    labels = np.load(run_dir / "labels.npy")
    ids = pd.read_csv(run_dir / "sample_ids.csv")["relpath"].tolist()
    pred = probs.argmax(1)
    out = []
    for k in range(NUM_CLASSES):
        ok = np.flatnonzero((labels == k) & (pred == k))
        if ok.size == 0:                       # fall back to any example
            ok = np.flatnonzero(labels == k)
            if ok.size == 0:
                continue
        best = ok[np.argsort(-probs[ok, k])][:n_per_class]
        for i in best:
            out.append({"idx": int(i), "relpath": ids[i], "label": k,
                        "conf": float(probs[i, k])})
    return out


def load_image(relpath: str, root: Path, size: int):
    with Image.open(root / relpath) as im:
        rgb = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    x = torch.from_numpy(((arr - IMAGENET_MEAN) / IMAGENET_STD)
                         .transpose(2, 0, 1)).unsqueeze(0)
    return arr, x


# --------------------------------------------------------------------------
# attribution methods
# --------------------------------------------------------------------------

def swin_target_layer(model, stage: int = -2):
    """
    Target the SECOND-TO-LAST Swin stage by default, not the last one.

    This was measured, not guessed. Swin's final stage is 7x7 at 224px, so a CAM
    from it is upsampled 32x, and the result is a ring of "attention" around the
    letterbox border in every image and every class - which reads as "the model
    looks at the scope edge" and is simply an interpolation artefact. At stage -2
    (14x14) the ring disappears and the maps land on mucosa: the nodular lesion in
    a Cancer frame, the dark lumen in a Polyp-Normal frame, and they then agree
    with SHAP and LIME, which are perturbation-based and cannot have this artefact.
    Stage -3 (28x28) resolves further but becomes texture-driven and noisy.

    Evidence kept at Outputs/figures/results/cam_layer_check.png. Publishing the
    stage -1 version would have asserted a border dependence the model does not
    have.
    """
    trunk = getattr(model, "backbone", model)
    layers = getattr(trunk, "layers", None)
    if layers is not None and len(layers) >= abs(stage):
        return layers[stage], True
    if layers is not None and len(layers):
        return layers[-1], True
    return trunk, True


def reshape_swin(tensor):
    """
    (B, H, W, C) or (B, N, C) -> (B, C, H, W) for pytorch_grad_cam.

    timm's Swin keeps the spatial layout as (B, H, W, C); the CAM code expects
    channels-first with two spatial dims. A sequence layout is also handled in
    case a block returns tokens.
    """
    if tensor.dim() == 4:
        return tensor.permute(0, 3, 1, 2)
    if tensor.dim() == 3:
        b, n, c = tensor.shape
        s = int(round(n ** 0.5))
        return tensor.reshape(b, s, s, c).permute(0, 3, 1, 2)
    return tensor


class LogitsOnly(torch.nn.Module):
    """
    The models return a dict; grad-cam, SHAP and LIME all want a bare tensor.

    Wrapping rather than editing the models keeps the contract (forward -> dict)
    intact for everything else.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["logits"]


def cam_maps(model, x, target, device):
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    wrapped = LogitsOnly(model)
    layer, _ = swin_target_layer(model)
    out = {}
    for name, Method in (("Grad-CAM", GradCAM), ("Grad-CAM++", GradCAMPlusPlus)):
        try:
            with Method(model=wrapped, target_layers=[layer],
                        reshape_transform=reshape_swin) as cam:
                g = cam(input_tensor=x.to(device),
                        targets=[ClassifierOutputTarget(target)])[0]
            out[name] = g
        except Exception as exc:                                   # noqa: BLE001
            print(f"    {name} failed: {type(exc).__name__}: {exc}")
            out[name] = None
    return out


def shap_map(model, x, target, background, device):
    """
    GradientExplainer: expected gradients over a background set.

    Chosen over KernelSHAP because kernel methods need thousands of forward
    passes per image on superpixels; expected gradients needs a few dozen and is
    the practical choice for a 27M-parameter transformer. The attribution is
    summed over colour channels, so the map answers "which pixels", not "which
    channel".
    """
    try:
        import shap
        wrapped = LogitsOnly(model)
        e = shap.GradientExplainer(wrapped, background.to(device))
        sv = e.shap_values(x.to(device), nsamples=48)
        arr = sv[target] if isinstance(sv, list) else sv[..., target]
        a = np.asarray(arr)[0]
        if a.ndim == 3:
            a = a.sum(0) if a.shape[0] == 3 else a.sum(-1)
        return np.abs(a)
    except Exception as exc:                                       # noqa: BLE001
        print(f"    SHAP failed: {type(exc).__name__}: {exc}")
        return None


def lime_map(model, rgb01, target, device, num_samples=600):
    """
    LIME over SLIC superpixels.

    Superpixel size matters here: too fine and every segment is a few pixels of
    homogeneous pink, so the surrogate has nothing to fit; too coarse and the
    whole lesion is one segment. 60 segments on a 224px frame is roughly
    lesion-scale.
    """
    try:
        from lime import lime_image
        from skimage.segmentation import slic

        def predict(batch_uint8):
            xs = ((batch_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN)
                  / IMAGENET_STD).transpose(0, 3, 1, 2)
            outs = []
            with torch.no_grad():
                for i in range(0, len(xs), 32):
                    t = torch.from_numpy(xs[i:i + 32]).to(device)
                    outs.append(F.softmax(model(t)["logits"].float(),
                                          dim=1).cpu().numpy())
            return np.concatenate(outs)

        expl = lime_image.LimeImageExplainer()
        ex = expl.explain_instance(
            (rgb01 * 255).astype(np.uint8), predict,
            labels=(target,), top_labels=None, hide_color=0,
            num_samples=num_samples,
            segmentation_fn=lambda im: slic(im, n_segments=60, compactness=10,
                                            start_label=0))
        seg = ex.segments
        weights = dict(ex.local_exp[target])
        m = np.zeros(seg.shape, dtype=np.float32)
        for sid, w in weights.items():
            m[seg == sid] = w
        return m
    except Exception as exc:                                       # noqa: BLE001
        print(f"    LIME failed: {type(exc).__name__}: {exc}")
        return None


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------

def overlay(rgb01, heat, cmap="jet", alpha=0.45, signed=False):
    if heat is None:
        return None
    h = np.asarray(heat, dtype=np.float32)
    if h.shape != rgb01.shape[:2]:
        h = np.asarray(Image.fromarray(h).resize(
            (rgb01.shape[1], rgb01.shape[0]), Image.Resampling.BILINEAR))
    if signed:
        m = np.abs(h).max() or 1.0
        h = h / (2 * m) + 0.5                  # centre 0 at mid-colour
    else:
        # np.ptp(h), not h.ptp(): the ndarray method was removed in NumPy 2.
        h = (h - h.min()) / (float(np.ptp(h)) or 1.0)
    colour = plt.get_cmap(cmap)(h)[..., :3]
    return np.clip((1 - alpha) * rgb01 + alpha * colour, 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="dap_air")
    ap.add_argument("--model", default="gastroair")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-root", default="raw")
    ap.add_argument("--lime-samples", type=int, default=600)
    ap.add_argument("--out", type=Path,
                    default=PROJECT_ROOT / "Outputs" / "figures" / "results"
                    / "R7_xai_per_class.png")
    args = ap.parse_args()

    run_id = (f"{args.model}__{args.variant}__gastropath"
              f"__f{args.fold}__s{args.seed}")
    run_dir = RUNS_DIR / run_id
    if not (run_dir / "checkpoint.pt").exists():
        print(f"error: no checkpoint at {run_dir}", file=sys.stderr)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"XAI for {run_id} on {device}")

    model, cfg = load_run_model(run_dir, device)
    root = IMAGE_ROOTS[args.image_root]
    examples = pick_examples(run_dir)
    print(f"  {len(examples)} example(s), one per class")

    # SHAP background: a handful of real frames, not zeros. A zero background
    # means "compared to a black image", and on letterboxed frames black is a
    # real image region, so the attribution would credit the padding.
    bg = torch.cat([load_image(e["relpath"], root, cfg.img_size)[1]
                    for e in examples[:min(5, len(examples))]])

    methods = ["Grad-CAM", "Grad-CAM++", "SHAP", "LIME"]
    rows = []
    for e in examples:
        print(f"  {CLASS_NAMES[e['label']]:<13} {Path(e['relpath']).name} "
              f"(conf {e['conf']:.3f})")
        rgb, x = load_image(e["relpath"], root, cfg.img_size)
        maps = cam_maps(model, x, e["label"], device)
        maps["SHAP"] = shap_map(model, x, e["label"], bg, device)
        maps["LIME"] = lime_map(model, rgb, e["label"], device,
                                args.lime_samples)
        rows.append((e, rgb, maps))

    fig, axes = plt.subplots(len(rows), 1 + len(methods),
                             figsize=(2.4 * (1 + len(methods)), 2.55 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (e, rgb, maps) in enumerate(rows):
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"{CLASS_NAMES[e['label']]}\nconf {e['conf']:.2f}",
                              fontsize=8)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("original", fontsize=9)
        for c, name in enumerate(methods, start=1):
            ax = axes[r, c]
            ax.axis("off")
            img = overlay(rgb, maps.get(name),
                          cmap="bwr" if name == "LIME" else "jet",
                          signed=(name == "LIME"))
            if img is None:
                ax.text(0.5, 0.5, "unavailable", ha="center", va="center",
                        fontsize=8, color="#888")
            else:
                ax.imshow(img)
            if r == 0:
                ax.set_title(name, fontsize=9)

    fig.suptitle(
        f"R7  Attribution for {args.variant} (fold {args.fold}), one "
        f"confidently-correct example per class\n"
        f"jet: high attribution = red.  LIME (bwr): red supports the class, "
        f"blue opposes it.",
        fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
