"""
Quality-Aware Adaptive 3D Gaussian Splatting (3DGS) Package.
Provides Gaussian-level and image-level feature extraction, no-reference quality scoring (NRQS),
dynamic quality-aware training controller, and controlled distortion benchmark suites.
"""

from .gaussian_features import extract_gaussian_features
from .image_features import extract_image_features, extract_multiview_image_features, get_deterministic_views
from .feature_fusion import fuse_quality_features
from .quality_model import QualityEstimator, NRQSEstimator
from .quality_controller import QualityController
from .distortions import apply_distortion, run_distortion_suite
from .visualization import generate_all_plots

__all__ = [
    "extract_gaussian_features",
    "extract_image_features",
    "extract_multiview_image_features",
    "get_deterministic_views",
    "fuse_quality_features",
    "QualityEstimator",
    "NRQSEstimator",
    "QualityController",
    "apply_distortion",
    "run_distortion_suite",
    "generate_all_plots",
]

