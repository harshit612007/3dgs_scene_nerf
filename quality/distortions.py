"""
Controlled 3DGS Distortion Benchmark Framework.
Applies controlled geometric, opacity, scale, color, and pruning perturbations
across multiple severity levels (Original, Mild, Moderate, Severe) to empirically
validate quality estimator monotonicity and perceptual sensitivity.
"""

import os
import csv
import copy
import torch
import torch.nn.functional as F
import numpy as np
import scipy.stats as stats

from .gaussian_features import extract_gaussian_features
from .image_features import extract_multiview_image_features, get_deterministic_views
from .feature_fusion import fuse_quality_features
from .quality_model import NRQSEstimator, QualityEstimator
from .visualization import plot_distortion_sensitivity


def clone_model(model):
    """Creates a distinct copy of GaussianModel with detached parameters."""
    from train import GaussianModel
    num_points = model.xyz.shape[0]
    clone = GaussianModel(num_points).to(model.xyz.device)
    clone.xyz.data.copy_(model.xyz.data)
    clone.features_dc.data.copy_(model.features_dc.data)
    clone.scaling.data.copy_(model.scaling.data)
    clone.rotation.data.copy_(model.rotation.data)
    clone.opacity.data.copy_(model.opacity.data)
    return clone


def apply_distortion(model, distortion_type: str, severity: str):
    """
    Applies a specified distortion at a given severity to a cloned GaussianModel.
    
    Supported types:
    - 'pruning'
    - 'position'
    - 'opacity'
    - 'scale'
    - 'color'
    
    Severities:
    - 'Original', 'Mild', 'Moderate', 'Severe'
    """
    distorted = clone_model(model)
    if severity == "Original":
        return distorted
        
    severity_factors = {
        "Mild": 1,
        "Moderate": 2,
        "Severe": 3
    }
    level = severity_factors.get(severity, 1)
    
    with torch.no_grad():
        if distortion_type == "pruning":
            # Prune active Gaussians by forcing their opacity strongly negative
            drop_rates = {"Mild": 0.15, "Moderate": 0.40, "Severe": 0.75}
            rate = drop_rates[severity]
            mask = torch.rand_like(distorted.opacity) < rate
            distorted.opacity.data[mask] = -15.0
            
        elif distortion_type == "position":
            # Add spatial Gaussian noise proportional to scene spread
            noise_scales = {"Mild": 0.03, "Moderate": 0.10, "Severe": 0.30}
            scale = noise_scales[severity]
            scene_std = distorted.xyz.data.std().item()
            noise = torch.randn_like(distorted.xyz.data) * (scene_std * scale)
            distorted.xyz.data.add_(noise)
            
        elif distortion_type == "opacity":
            # Decay opacities (simulating incomplete convergence / ghosting)
            decay_shifts = {"Mild": -0.8, "Moderate": -2.0, "Severe": -4.5}
            shift = decay_shifts[severity]
            distorted.opacity.data.add_(shift)
            
        elif distortion_type == "scale":
            # Add noise to scaling in log space, introducing blur and needles
            scale_noise_stds = {"Mild": 0.35, "Moderate": 0.90, "Severe": 2.00}
            std = scale_noise_stds[severity]
            noise = torch.randn_like(distorted.scaling.data) * std
            distorted.scaling.data.add_(noise)
            
        elif distortion_type == "color":
            # Add chromatic noise to features_dc
            color_noise_stds = {"Mild": 0.30, "Moderate": 0.80, "Severe": 1.80}
            std = color_noise_stds[severity]
            noise = torch.randn_like(distorted.features_dc.data) * std
            distorted.features_dc.data.add_(noise)
            
        else:
            raise ValueError(f"Unknown distortion type: {distortion_type}")
            
    return distorted


def run_distortion_suite(
    model,
    cameras: list,
    render_fn,
    bg_color: torch.Tensor,
    estimator: QualityEstimator = None,
    output_dir: str = "outputs/distortion_experiment",
    num_views: int = 6,
    resolution: int = 128
) -> dict:
    """
    Executes the full controlled distortion benchmark on a trained GaussianModel.
    Measures predicted NRQS and PSNR (against ground truth) across all distortion types
    and severity levels, validating monotonic sensitivity.
    """
    if estimator is None:
        estimator = NRQSEstimator()
        
    os.makedirs(output_dir, exist_ok=True)
    diagnostic_cams = get_deterministic_views(cameras, num_views=num_views, target_resolution=resolution)
    
    distortion_types = [
        ("pruning", "Gaussian Pruning"),
        ("position", "Position Perturbation"),
        ("opacity", "Opacity Attenuation"),
        ("scale", "Scale Distortion"),
        ("color", "Color Noise"),
    ]
    severities = ["Original", "Mild", "Moderate", "Severe"]
    
    results = {}
    csv_rows = []
    
    print("\n" + "=" * 55)
    print("RUNNING 3DGS CONTROLLED DISTORTION BENCHMARK")
    print("=" * 55)
    
    for dist_id, dist_name in distortion_types:
        results[dist_name] = {}
        print(f"\n[Distortion: {dist_name}]")
        
        for sev in severities:
            # Create degraded model
            degraded_model = apply_distortion(model, dist_id, sev)
            
            # Render views
            with torch.no_grad():
                rendered_views = [render_fn(cam, degraded_model, bg_color) for cam in diagnostic_cams]
                
                # Extract features & predict NRQS
                g_feat = extract_gaussian_features(degraded_model)
                i_feat = extract_multiview_image_features(rendered_views)
                fused = fuse_quality_features(g_feat, i_feat)
                nrqs = estimator.predict(fused)
                
                # Compute ground-truth PSNR across diagnostic views
                psnr_vals = []
                for cam, rend in zip(diagnostic_cams, rendered_views):
                    if cam.get("gt_image") is not None:
                        gt = cam["gt_image"]
                        mse = F.mse_loss(rend, gt).item()
                        if mse > 1e-10:
                            psnr = -10.0 * np.log10(mse)
                        else:
                            psnr = 50.0
                        psnr_vals.append(psnr)
                mean_psnr = float(np.mean(psnr_vals)) if psnr_vals else 0.0
                
            results[dist_name][sev] = nrqs
            print(f"  Level: {sev:<10} | NRQS: {nrqs:>5.2f} | PSNR: {mean_psnr:>5.2f} dB | Active: {g_feat['active_gaussians']}")
            
            csv_rows.append({
                "distortion_type": dist_name,
                "severity": sev,
                "nrqs": nrqs,
                "psnr": mean_psnr,
                "active_gaussians": g_feat["active_gaussians"],
                "sharpness": fused["norm_sharpness"],
                "edge_density": fused["norm_edge_richness"],
                "multiview_consistency": fused["norm_multiview_consistency"]
            })
            
        # Monotonicity & Statistical Analysis for this distortion type
        q_vals = [results[dist_name][s] for s in severities]
        severity_ranks = [0, 1, 2, 3]
        
        is_strictly_decreasing = all(q_vals[i] > q_vals[i+1] for i in range(len(q_vals)-1))
        is_weakly_decreasing = all(q_vals[i] >= q_vals[i+1] for i in range(len(q_vals)-1))
        
        # Spearman correlation (expected negative for degrading quality)
        spearman_rho, spearman_p = stats.spearmanr(severity_ranks, q_vals)
        if np.isnan(spearman_rho):
            spearman_rho = 0.0
            
        # Deviations: upward jumps that violate non-increasing monotonicity
        upward_jumps = [max(0.0, q_vals[i+1] - q_vals[i]) for i in range(len(q_vals)-1)]
        max_deviation = max(upward_jumps)
        total_deviation = sum(upward_jumps)
        overall_trend = "Decreasing" if q_vals[-1] < q_vals[0] else ("Flat" if q_vals[-1] == q_vals[0] else "Increasing")
        
        print(f"  --> Monotonicity Status: {'Strictly Decreasing' if is_strictly_decreasing else ('Weakly Decreasing' if is_weakly_decreasing else 'Non-Monotonic')}")
        print(f"      Spearman Rho: {spearman_rho:+.3f} (p={spearman_p:.4f}) | Max Upward Jump: {max_deviation:.2f} | Total Inversion: {total_deviation:.2f} | Net Trend: {overall_trend}")

    # Save detailed CSV
    csv_path = os.path.join(output_dir, "distortion_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
        
    # Save monotonicity summary CSV
    summary_rows = []
    for dist_id, dist_name in distortion_types:
        q_vals = [results[dist_name][s] for s in severities]
        is_strict = all(q_vals[i] > q_vals[i+1] for i in range(len(q_vals)-1))
        is_weak = all(q_vals[i] >= q_vals[i+1] for i in range(len(q_vals)-1))
        rho, _ = stats.spearmanr([0, 1, 2, 3], q_vals)
        if np.isnan(rho): rho = 0.0
        upward_jumps = [max(0.0, q_vals[i+1] - q_vals[i]) for i in range(len(q_vals)-1)]
        summary_rows.append({
            "distortion": dist_name,
            "strictly_monotonic": is_strict,
            "weakly_monotonic": is_weak,
            "spearman_rho": round(float(rho), 3),
            "max_upward_deviation": round(max(upward_jumps), 2),
            "total_upward_deviation": round(sum(upward_jumps), 2),
            "net_trend": "Decreasing" if q_vals[-1] < q_vals[0] else ("Flat" if q_vals[-1] == q_vals[0] else "Increasing"),
            "original_score": q_vals[0],
            "severe_score": q_vals[-1],
        })
        
    summary_csv_path = os.path.join(output_dir, "distortion_monotonicity_summary.csv")
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
        
    # Generate Sensitivity Plot
    plot_path = os.path.join(output_dir, "quality_vs_distortion.png")
    plot_distortion_sensitivity(results, plot_path)
    
    print("\n" + "=" * 55)
    print(f"Benchmark Complete! Detailed results saved to {csv_path}")
    print(f"Monotonicity summary saved to {summary_csv_path}")
    print(f"Sensitivity plot saved to {plot_path}")
    print("=" * 55 + "\n")
    
    return results

