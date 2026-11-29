"""
Evaluation and Benchmarking CLI/Module for 3D Gaussian Splatting Quality.
Provides standalone inspection of saved checkpoints and .ply point clouds,
computing NRQS no-reference scores alongside reference PSNR/SSIM metrics.
"""

import os
import argparse
import torch
import numpy as np

from .gaussian_features import extract_gaussian_features
from .image_features import extract_multiview_image_features, get_deterministic_views
from .feature_fusion import fuse_quality_features
from .quality_model import NRQSEstimator
from .distortions import run_distortion_suite


def evaluate_model_quality(
    model,
    cameras: list,
    render_fn,
    bg_color: torch.Tensor,
    num_views: int = 6,
    resolution: int = 128
) -> dict:
    """
    Evaluates quality of a trained GaussianModel on deterministic views.
    Returns NRQS, component scores, and ground-truth PSNR if available.
    """
    diagnostic_cams = get_deterministic_views(cameras, num_views=num_views, target_resolution=resolution)
    with torch.no_grad():
        rendered_views = [render_fn(cam, model, bg_color) for cam in diagnostic_cams]
        g_feat = extract_gaussian_features(model)
        i_feat = extract_multiview_image_features(rendered_views)
        fused = fuse_quality_features(g_feat, i_feat)
        estimator = NRQSEstimator()
        nrqs = estimator.predict(fused)
        
        psnr_vals = []
        for cam, rend in zip(diagnostic_cams, rendered_views):
            if cam.get("gt_image") is not None:
                gt = cam["gt_image"]
                mse = torch.nn.functional.mse_loss(rend, gt).item()
                psnr = -10.0 * np.log10(mse) if mse > 1e-10 else 50.0
                psnr_vals.append(psnr)
        mean_psnr = float(np.mean(psnr_vals)) if psnr_vals else None

    return {
        "nrqs": nrqs,
        "psnr": mean_psnr,
        "active_gaussians": g_feat["active_gaussians"],
        "active_ratio": g_feat["active_ratio"],
        "sharpness": fused["norm_sharpness"],
        "edge_richness": fused["norm_edge_richness"],
        "contrast": fused["norm_contrast"],
        "multiview_consistency": fused["norm_multiview_consistency"],
        "geom_regularity": fused["norm_geometric_regularity"],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate 3DGS Quality (NRQS + PSNR)")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to dataset")
    parser.add_argument("--ply_path", type=str, default=None, help="Path to saved .ply file")
    parser.add_argument("--output_dir", type=str, default="outputs/eval", help="Output directory")
    parser.add_argument("--resolution", type=int, default=128, help="Evaluation resolution")
    parser.add_argument("--run_distortions", action="store_true", help="Run controlled distortion benchmark")
    args = parser.parse_args()

    from train import GaussianModel, render, load_dataset, device

    os.makedirs(args.output_dir, exist_ok=True)
    cameras = load_dataset(args.dataset_path, args.resolution, white_background=False)
    bg_color = torch.tensor([0.0, 0.0, 0.0], device=device)

    model = GaussianModel(0).to(device)
    if args.ply_path and os.path.exists(args.ply_path):
        model.load_ply(args.ply_path)
        model.to(device)
    else:
        raise ValueError(f"Valid --ply_path required! Given: {args.ply_path}")

    print("\n--- Evaluating Model Quality ---")
    results = evaluate_model_quality(model, cameras, render, bg_color, num_views=6, resolution=args.resolution)
    for k, v in results.items():
        if v is not None:
            if isinstance(v, float):
                print(f"  {k:<24}: {v:.4f}")
            else:
                print(f"  {k:<24}: {v}")

    if args.run_distortions:
        run_distortion_suite(model, cameras, render, bg_color, output_dir=args.output_dir, resolution=args.resolution)


if __name__ == "__main__":
    main()

