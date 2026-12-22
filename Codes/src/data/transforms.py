"""
Augmentation pipelines for the letterboxed endoscopy frames.

Three modes, selected by DataConfig.augment:

    none      resize only - the val/test pipeline, fully deterministic
    standard  conservative RandomResizedCrop + flips + small rotation
              + mild colour jitter
    strong    the above with a wider crop range, a larger rotation cap and
              added blur / sensor noise

WHY THE GEOMETRY IS DELIBERATELY TIMID
--------------------------------------
Every frame is letterboxed by frame.py: a rounded scope aperture filling
~86 % of the 512x512 canvas (PLAN.md measured 82-87 %), surrounded by black
padding.  That makes the usual augmentation defaults actively harmful.

  * Translation drags padding inward, so a black wedge lands on mucosa in the
    middle of the view - an artefact that never occurs at test time and that a
    network is free to key on.  Nothing here translates, which rules out
    ShiftScaleRotate and Affine's translate_px/translate_percent.
  * Reflect/replicate borders are worse than translation: they synthesise fake
    mucosa *outside* the aperture, teaching the model that tissue can live
    where padding belongs.  Every geometric op therefore fills with 0, which
    is exactly the colour of the real letterbox.
  * A large rotation clips the aperture corners asymmetrically.  The scope
    rolls freely inside the lumen so orientation carries no label information,
    but the padding is nailed to the canvas, so rotation is capped at 10-15
    degrees instead of the customary 45-90.
  * Aggressive cropping cuts the aperture off centre.  RandomResizedCrop is
    held at scale >= 0.70 with a near-square aspect ratio: that can shave a
    sliver off the aperture edge, but it can never insert padding into the
    interior.  Losing a sliver is the safe direction for this failure mode.

Flips are free.  The letterbox is symmetric about both axes, so a flipped
frame is still a valid letterboxed frame.

WHY THE PHOTOMETRIC PART IS NOT TIMID
-------------------------------------
PLAN.md 3.7 measured that class identity is partly encoded in acquisition
statistics: a Random Forest on six low-level quality features alone reaches
0.5137 grouped accuracy, with Cancer the softest and most saturated class and
Polyp Normal the sharpest.  Jittering precisely those axes - brightness,
contrast, saturation, sharpness (blur) and sensor noise - is the training-time
counterpart of that probe: it makes the shortcut less predictive of the label
while leaving geometry alone.  That is why "strong" escalates blur and noise
rather than adding affine warping.

Hue is the one photometric axis kept almost frozen.  Endoscopic tissue is
genuinely red and erythema *is* the pathological signal in reflux
oesophagitis; PLAN.md 3.8 rejected gray-world white balance for destroying
exactly that.  A hue-rotating augmentation would do the same thing at training
time, so the range stays at a couple of percent.
"""
from __future__ import annotations

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

# ImageNet mean/std.  Chosen because every baseline in T4 (ResNet50,
# EfficientNet-B0, ViT, Swin, DeiT) ships ImageNet-pretrained weights that were
# fitted under exactly this normalisation, and the proposed model must see the
# identical input distribution for the comparison to be about architecture
# rather than about preprocessing.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

AUGMENT_MODES = ("none", "standard", "strong")

# Geometry budget - see the module docstring for why these are small.
RRC_SCALE = {"standard": (0.80, 1.00), "strong": (0.70, 1.00)}
RRC_RATIO = (0.90, 1.11)          # near-square; the aperture is not elastic
ROTATE_LIMIT = {"standard": 10, "strong": 15}
ROTATE_P = {"standard": 0.5, "strong": 0.7}

# Photometric budget, as multiplicative ranges around 1.0.
JITTER = {
    "standard": dict(brightness=(0.85, 1.15), contrast=(0.85, 1.15),
                     saturation=(0.85, 1.15), hue=(-0.02, 0.02), p=0.5),
    "strong": dict(brightness=(0.70, 1.30), contrast=(0.70, 1.30),
                   saturation=(0.70, 1.30), hue=(-0.04, 0.04), p=0.8),
}


def build_transform(augment: str = "standard", img_size: int = 224) -> A.Compose:
    """
    The pipeline for one split.  Output is float32 CHW, ImageNet-normalised.

    `area_for_downscale="image"` makes albumentations use INTER_AREA whenever
    it is shrinking, which matters here: every source frame is 512x512 and
    every target is smaller, so bilinear would alias the mucosal texture that
    the model is meant to read.
    """
    if augment not in AUGMENT_MODES:
        raise ValueError(f"augment must be one of {AUGMENT_MODES}, got {augment!r}")
    if int(img_size) <= 0:
        raise ValueError(f"img_size must be positive, got {img_size}")
    img_size = int(img_size)

    ops: list = []
    if augment == "none":
        ops.append(A.Resize(img_size, img_size, area_for_downscale="image"))
    else:
        ops += [
            A.RandomResizedCrop(size=(img_size, img_size), scale=RRC_SCALE[augment],
                                ratio=RRC_RATIO, area_for_downscale="image", p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            # fill=0 keeps any pixel rotated in from outside black, so the
            # letterbox stays a letterbox instead of becoming invented tissue.
            A.Rotate(limit=ROTATE_LIMIT[augment], interpolation=cv2.INTER_LINEAR,
                     border_mode=cv2.BORDER_CONSTANT, fill=0, p=ROTATE_P[augment]),
            A.ColorJitter(**JITTER[augment]),
        ]
        if augment == "strong":
            ops += [
                A.GaussianBlur(blur_limit=(3, 7), sigma_limit=(0.2, 1.5), p=0.25),
                # std_range is a fraction of the 0-255 range, so this is roughly
                # 5-20 grey levels of sigma - visible but not destructive.
                A.GaussNoise(std_range=(0.02, 0.08), mean_range=(0.0, 0.0),
                             per_channel=True, p=0.25),
            ]

    ops += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ]
    # seed is left unset on purpose: dataset.py reseeds each DataLoader worker,
    # and a fixed seed here would hand every worker the identical augmentation
    # stream.  The "none" pipeline has no randomness to seed.
    return A.Compose(ops)


def describe_transform(transform: A.Compose) -> list[str]:
    """
    One readable line per op, for config.yaml snapshots and T1_Preprocessing.

    The paper has to state what augmentation was applied; deriving that string
    from the live object means the table can never drift from the code.
    """
    lines = []
    for step in A.to_dict(transform)["transform"]["transforms"]:
        step = dict(step)
        name = str(step.pop("__class_fullname__")).rsplit(".", 1)[-1]
        args = ", ".join(f"{k}={v}" for k, v in step.items())
        lines.append(f"{name}({args})")
    return lines


__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "AUGMENT_MODES", "RRC_SCALE",
           "RRC_RATIO", "ROTATE_LIMIT", "JITTER",
           "build_transform", "describe_transform"]
