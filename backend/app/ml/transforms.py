"""Image transforms for H&E histopathology.

* Images are resized by their short side, so the 700x460 BreaKHis images are
  no longer squashed to a square.
* Training uses random 224x224 crops, right-angle rotations (tissue has no
  orientation) and stain augmentation in HED colour space.
* Evaluation covers the whole image with several 224x224 crops along the long
  side; the model's probabilities are averaged over the crops.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision import transforms

from app.config import get_settings

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Ruifrok & Johnston stain vectors (as used by scikit-image's rgb2hed).
RGB_FROM_HED = torch.tensor([
    [0.65, 0.70, 0.29],
    [0.07, 0.99, 0.11],
    [0.27, 0.57, 0.78],
])
RGB_FROM_HED = RGB_FROM_HED / RGB_FROM_HED.norm(dim=1, keepdim=True)
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)
_EPS = 1e-6


def _rgb_to_hed(image: torch.Tensor) -> torch.Tensor:
    optical_density = -torch.log(image.clamp_min(_EPS))
    return torch.einsum("chw,cd->dhw", optical_density, HED_FROM_RGB)


def _hed_to_rgb(hed: torch.Tensor) -> torch.Tensor:
    optical_density = torch.einsum("dhw,dc->chw", hed, RGB_FROM_HED)
    return torch.exp(-optical_density).clamp(0.0, 1.0)


class HEDShift:
    """Scale and shift the haematoxylin/eosin/DAB channels by fixed amounts."""

    def __init__(self, alpha=(1.0, 1.0, 1.0), beta=(0.0, 0.0, 0.0)):
        self.alpha = torch.tensor(alpha).view(3, 1, 1)
        self.beta = torch.tensor(beta).view(3, 1, 1)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return _hed_to_rgb(_rgb_to_hed(image) * self.alpha + self.beta)


class HEDJitter:
    """Random stain augmentation (Tellez et al., 2018)."""

    def __init__(self, sigma: float = 0.05, bias: float = 0.05):
        self.sigma = sigma
        self.bias = bias

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        alpha = 1.0 + (torch.rand(3, 1, 1) * 2 - 1) * self.sigma
        beta = (torch.rand(3, 1, 1) * 2 - 1) * self.bias
        return _hed_to_rgb(_rgb_to_hed(image) * alpha + beta)


class RandomRightAngleRotation:
    def __call__(self, image):
        return TF.rotate(image, 90 * random.randint(0, 3))


# Fixed colour profiles that simulate scanner/staining differences between
# hospitals for the ``feature_skew`` partition.
HOSPITAL_STAIN_PROFILES = {
    1: HEDShift(alpha=(1.15, 0.90, 1.0), beta=(0.03, -0.02, 0.0)),
    2: HEDShift(alpha=(1.00, 1.00, 1.0), beta=(0.00, 0.00, 0.0)),
    3: HEDShift(alpha=(0.85, 1.15, 1.0), beta=(-0.03, 0.03, 0.0)),
}


def hospital_stain_shift(hospital_id: int) -> HEDShift:
    """Fixed colour profile for a simulated hospital's stain/scanner.

    Hospitals 1-3 keep their original profiles. Later hospitals get their
    own profile, spread around the same range, so no two hospitals share one.
    """
    if hospital_id in HOSPITAL_STAIN_PROFILES:
        return HOSPITAL_STAIN_PROFILES[hospital_id]
    angle = 2.39996 * hospital_id  # golden angle: well spread for any count
    h, e = 0.15 * np.cos(angle), 0.15 * np.sin(angle)
    return HEDShift(alpha=(1 + h, 1 + e, 1.0), beta=(0.2 * h, 0.2 * e, 0.0))


class MultiCrop:
    """Resize by the short side and take ``n`` square crops along the long side.

    Returns a tensor of shape ``[n, 3, 224, 224]`` so that images of slightly
    different sizes (BreaKHis has 700x460 and 700x456) still batch together.
    """

    def __init__(self, crops: int = 3, size: int = IMAGE_SIZE, color=None):
        if crops < 1:
            raise ValueError("crops must be at least 1.")
        self.crops = crops
        self.size = size
        self.color = color
        self.resize = transforms.Resize(size)
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, image) -> torch.Tensor:
        tensor = TF.to_tensor(self.resize(image))
        if self.color is not None:
            tensor = self.color(tensor)
        _, height, width = tensor.shape
        size = self.size
        if height < size or width < size:
            tensor = TF.center_crop(tensor, [max(height, size), max(width, size)])
            _, height, width = tensor.shape

        if self.crops == 1:
            offsets = [((height - size) // 2, (width - size) // 2)]
        elif width >= height:
            top = (height - size) // 2
            offsets = [
                (top, round(i * (width - size) / (self.crops - 1)))
                for i in range(self.crops)
            ]
        else:
            left = (width - size) // 2
            offsets = [
                (round(i * (height - size) / (self.crops - 1)), left)
                for i in range(self.crops)
            ]

        return torch.stack([
            self.normalize(tensor[:, top:top + size, left:left + size])
            for top, left in offsets
        ])


def get_train_transforms(hospital_id: int | None = None, stain_shift: bool = False):
    steps = [
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        RandomRightAngleRotation(),
        transforms.ToTensor(),
    ]
    if stain_shift:
        if hospital_id is None:
            raise ValueError("stain_shift requires a hospital_id.")
        steps.append(hospital_stain_shift(hospital_id))
    steps += [
        HEDJitter(sigma=0.05, bias=0.05),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def get_evaluation_transforms(
    crops: int | None = None,
    hospital_id: int | None = None,
    stain_shift: bool = False,
):
    color = hospital_stain_shift(hospital_id) if stain_shift else None
    return MultiCrop(crops if crops is not None else get_settings().eval_crops, color=color)
