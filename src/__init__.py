# src/__init__.py
"""ISLES22_UNet_DualDecoder package.

Expose the model constructor, generator and utility helpers for convenient imports like:
  from src import DualDecoderUNet, DataGeneratorDual, build_patient_slice_map
"""

# Package version (bump when you make breaking changes)
__version__ = "0.1.0"

# Public API
from .model import DualDecoderUNet, dice_loss, dice_coef
from .data_generator import DataGeneratorDual
from .utils import Crop_or_pad_image, build_patient_slice_map

__all__ = [
    "DualDecoderUNet",
    "dice_loss",
    "dice_coef",
    "DataGeneratorDual",
    "Crop_or_pad_image",
    "build_patient_slice_map",
    "__version__",
]
