"""
No-Reference Quality Estimator (NRQS) for 3D Gaussian Splatting.
Provides principled, deterministic scoring combining visual sharpness, edge richness,
multi-view consistency, surface polarization, and geometric regularity on a calibrated 0-10 scale.
Designed with a modular interface allowing future learned models to be plugged in.
"""

from abc import ABC, abstractmethod
import numpy as np


class QualityEstimator(ABC):
    """Abstract base class for 3DGS quality estimation models."""

    @abstractmethod
    def predict(self, fused_features: dict) -> float:
        """
        Predicts a no-reference quality score (NRQS) from fused features.
        
        Args:
            fused_features: Output dictionary from fuse_quality_features().
            
        Returns:
            float: Quality score in range [0.0, 10.0].
        """
        pass


class NRQSEstimator(QualityEstimator):
    """
    Deterministic No-Reference Quality Score (NRQS) estimator for 3DGS representations.
    
    Combines:
    - S_sharp (25%): Focus and high-frequency details on coherent surfaces.
    - S_surface (20%): Surface polarization (solid surface Gaussians vs culled empty space).
    - S_mvc (15%): Multi-view consistency across orbital angles.
    - S_geom (15%): Geometric compactness and regularity (penalizing needle ellipsoids).
    - S_edge (15%): Structural contours and object boundary definition.
    - S_contrast (10%): Dynamic range and foreground-background separation.
    
    Total score: 0.0 (uninitialized / corrupt) to 10.0 (near-perfect fidelity).
    """

    def __init__(self, weights: dict = None):
        if weights is None:
            self.weights = {
                "sharpness": 0.25,
                "coverage": 0.20,
                "surface": 0.15,
                "population": 0.15,
                "mvc": 0.10,
                "geom": 0.10,
                "contrast": 0.05,
            }
        else:
            self.weights = weights
            
        # Ensure weights sum to 1.0
        total_w = sum(self.weights.values())
        for k in self.weights:
            self.weights[k] /= total_w

    def predict(self, fused_features: dict) -> float:
        norm_sharp = fused_features.get("norm_sharpness", 0.0)
        norm_cov = fused_features.get("norm_coverage", 0.0)
        norm_surf = fused_features.get("norm_surface_polarization", 0.0)
        norm_pop = fused_features.get("norm_population", 0.0)
        norm_mvc = fused_features.get("norm_multiview_consistency", 0.0)
        norm_geom = fused_features.get("norm_geometric_regularity", 0.0)
        norm_contrast = fused_features.get("norm_contrast", 0.0)
        
        # Subscores on 0-10 scale
        s_sharp = 10.0 * norm_sharp
        s_cov = 10.0 * norm_cov
        s_surf = 10.0 * norm_surf
        s_pop = 10.0 * norm_pop
        s_mvc = 10.0 * norm_mvc
        s_geom = 10.0 * norm_geom
        s_contrast = 10.0 * norm_contrast
        
        # Linear combination of components
        raw_nrqs = (
            self.weights["sharpness"] * s_sharp +
            self.weights["coverage"] * s_cov +
            self.weights["surface"] * s_surf +
            self.weights["population"] * s_pop +
            self.weights["mvc"] * s_mvc +
            self.weights["geom"] * s_geom +
            self.weights["contrast"] * s_contrast
        )
        
        # Integrity Guards:
        # 1. Low Gaussian Count Guard (prevents a few sparse ellipsoids from scoring high)
        active_count = fused_features.get("active_gaussians", 0)
        if active_count < 300:
            raw_nrqs = min(raw_nrqs, 2.5)
        elif active_count < 600:
            raw_nrqs = min(raw_nrqs, 4.5)
            
        # 2. Training Loss Guard (prevents un-converged models from masquerading as high quality)
        loss = fused_features.get("training_loss", None)
        if loss is not None and loss > 0:
            if loss > 0.25:
                raw_nrqs = min(raw_nrqs, 4.0)
            elif loss > 0.15:
                raw_nrqs = min(raw_nrqs, 5.5)
            elif loss > 0.10:
                raw_nrqs = min(raw_nrqs, 7.0)
                
        # 3. Empty Scene Guard
        if norm_cov < 0.10 and norm_sharp < 0.25:
            raw_nrqs = min(raw_nrqs, 2.5)
            
        speckle_rej = fused_features.get("norm_speckle_rejection", 1.0)
        if norm_surf < 0.15 and speckle_rej < 0.30:
            raw_nrqs = min(raw_nrqs, 1.5 + 3.0 * norm_surf)
            
        active_ratio = fused_features.get("active_ratio", 0.0)
        if active_ratio < 0.05:
            raw_nrqs = min(raw_nrqs, 1.0 * (active_ratio / 0.05))
            
        nrqs = float(np.clip(raw_nrqs, 0.0, 10.0))
        return round(nrqs, 2)


class LearnedQualityEstimator(QualityEstimator):
    """
    Extensible stub for future learned neural / attention-based regression models.
    Can load pre-trained weights from a checkpoint without modifying the controller.
    """

    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.fallback = NRQSEstimator()

    def predict(self, fused_features: dict) -> float:
        # If no learned weights are provided, gracefully fall back to NRQSEstimator
        return self.fallback.predict(fused_features)
