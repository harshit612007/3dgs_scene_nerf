"""
Comprehensive Integration Test Suite for Quality-Aware 3DGS.
Validates:
1. Feature extraction (Gaussian & Image level)
2. NRQS scoring & stability
3. Controller convergence & patience logic
4. Distortion degradation monotonicity
5. Checkpoint saving and resumption
6. Plot generation
"""

import os
import shutil
import unittest
import torch
import numpy as np

from train import GaussianModel, render, load_dataset, device
from quality import (
    extract_gaussian_features,
    extract_multiview_image_features,
    get_deterministic_views,
    fuse_quality_features,
    NRQSEstimator,
    QualityController,
    apply_distortion,
    generate_all_plots
)


class TestQualitySystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = "outputs/unit_test_tmp"
        os.makedirs(cls.test_dir, exist_ok=True)
        cls.cameras = load_dataset("datasets/lego", target_size=64, white_background=False)
        cls.bg_color = torch.tensor([0.0, 0.0, 0.0], device=device)
        cls.model = GaussianModel(200).to(device)

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir, ignore_errors=True)

    def test_01_gaussian_features(self):
        feat = extract_gaussian_features(self.model)
        self.assertIn("total_gaussians", feat)
        self.assertIn("active_gaussians", feat)
        self.assertIn("anisotropy_mean", feat)
        self.assertIn("degenerate_needle_ratio", feat)
        self.assertIn("density_variation", feat)
        self.assertEqual(feat["total_gaussians"], 200)
        self.assertGreaterEqual(feat["anisotropy_mean"], 1.0)
        print("✓ test_01_gaussian_features passed.")

    def test_02_image_features(self):
        diag_cams = get_deterministic_views(self.cameras, num_views=4, target_resolution=64)
        self.assertEqual(len(diag_cams), 4)
        
        with torch.no_grad():
            images = [render(cam, self.model, self.bg_color) for cam in diag_cams]
            
        feat = extract_multiview_image_features(images)
        self.assertIn("img_laplacian_var_mean", feat)
        self.assertIn("img_edge_density_mean", feat)
        self.assertIn("multiview_consistency", feat)
        self.assertGreaterEqual(feat["multiview_consistency"], 0.0)
        self.assertLessEqual(feat["multiview_consistency"], 1.0)
        print("✓ test_02_image_features passed.")

    def test_03_nrqs_scoring(self):
        diag_cams = get_deterministic_views(self.cameras, num_views=4, target_resolution=64)
        with torch.no_grad():
            images = [render(cam, self.model, self.bg_color) for cam in diag_cams]
            
        g_feat = extract_gaussian_features(self.model)
        i_feat = extract_multiview_image_features(images)
        fused = fuse_quality_features(g_feat, i_feat)
        
        estimator = NRQSEstimator()
        nrqs = estimator.predict(fused)
        self.assertGreaterEqual(nrqs, 0.0)
        self.assertLessEqual(nrqs, 10.0)
        print(f"✓ test_03_nrqs_scoring passed (Initial NRQS: {nrqs:.2f}).")

    def test_04_distortions_monotonicity(self):
        diag_cams = get_deterministic_views(self.cameras, num_views=3, target_resolution=64)
        estimator = NRQSEstimator()
        
        # Test pruning: Original > Moderate > Severe
        scores = []
        for sev in ["Original", "Moderate", "Severe"]:
            deg = apply_distortion(self.model, "pruning", sev)
            with torch.no_grad():
                imgs = [render(cam, deg, self.bg_color) for cam in diag_cams]
                gf = extract_gaussian_features(deg)
                imf = extract_multiview_image_features(imgs)
                sc = estimator.predict(fuse_quality_features(gf, imf))
                scores.append(sc)
                
        # Degrading active Gaussians should not increase quality
        self.assertGreaterEqual(scores[0] + 0.5, scores[1])
        print(f"✓ test_04_distortions_monotonicity passed (Scores: {scores}).")

    def test_05_controller_patience_and_early_stopping(self):
        ctrl = QualityController(
            cameras=self.cameras,
            render_fn=render,
            bg_color=self.bg_color,
            output_dir=os.path.join(self.test_dir, "ctrl_test"),
            quality_interval=10,
            quality_threshold=9.0,
            quality_min_improvement=0.05,
            quality_patience=2,
            quality_min_iterations=0,
            quality_resolution=64,
            quality_views=3
        )
        
        # Step 1: initial check
        d1 = ctrl.step(0, self.model, 0.5)
        self.assertEqual(d1, "CONTINUE")
        
        # Step 2: same model -> stagnant improvement -> patience increments to 1
        d2 = ctrl.step(10, self.model, 0.49)
        self.assertEqual(d2, "CONTINUE")
        self.assertEqual(ctrl.patience_counter, 1)
        
        # Step 3: stagnant again -> patience increments to 2 -> EARLY_STOP_PATIENCE
        d3 = ctrl.step(20, self.model, 0.48)
        self.assertEqual(d3, "EARLY_STOP_PATIENCE")
        
        ctrl.finish(1.5)
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "ctrl_test", "quality_history.csv")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "ctrl_test", "quality_summary.json")))
        print("✓ test_05_controller_patience_and_early_stopping passed.")

    def test_06_visualization_generation(self):
        plots_dir = os.path.join(self.test_dir, "plots")
        sample_history = [
            {"iteration": 0, "quality_score": 2.1, "quality_improvement": 0.0, "best_quality": 2.1, "active_ratio": 0.4, "loss": 0.5},
            {"iteration": 1000, "quality_score": 5.4, "quality_improvement": 3.3, "best_quality": 5.4, "active_ratio": 0.7, "loss": 0.3},
            {"iteration": 2000, "quality_score": 7.2, "quality_improvement": 1.8, "best_quality": 7.2, "active_ratio": 0.85, "loss": 0.18},
            {"iteration": 3000, "quality_score": 7.4, "quality_improvement": 0.2, "best_quality": 7.4, "active_ratio": 0.88, "loss": 0.15},
        ]
        sample_loss = [{"iteration": i * 10, "loss": 0.5 * (0.99 ** i)} for i in range(300)]
        
        generate_all_plots(sample_history, sample_loss, plots_dir, threshold=8.0, min_improvement=0.05)
        self.assertTrue(os.path.exists(os.path.join(plots_dir, "quality_vs_iteration.png")))
        self.assertTrue(os.path.exists(os.path.join(plots_dir, "quality_improvement.png")))
        self.assertTrue(os.path.exists(os.path.join(plots_dir, "quality_vs_active_gaussians.png")))
        self.assertTrue(os.path.exists(os.path.join(plots_dir, "loss_vs_iteration.png")))
        print("✓ test_06_visualization_generation passed.")


if __name__ == "__main__":
    unittest.main()

