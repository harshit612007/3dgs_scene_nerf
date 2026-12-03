"""
Quality-Aware Adaptive Training Controller for 3D Gaussian Splatting.
Tracks quality trends, evaluates convergence criteria, manages patience counters,
executes early stopping decisions, and records full experimental histories.
"""

import os
import csv
import json
import time
import traceback
import torch

from .gaussian_features import extract_gaussian_features
from .image_features import extract_multiview_image_features, get_deterministic_views
from .feature_fusion import fuse_quality_features
from .quality_model import NRQSEstimator, QualityEstimator
from .visualization import generate_all_plots


class QualityController:
    """
    Controls 3DGS training adaptively based on periodic quality estimation.
    """

    def __init__(
        self,
        cameras: list,
        render_fn,
        bg_color: torch.Tensor,
        output_dir: str,
        quality_interval: int = 1000,
        quality_threshold: float = 8.5,
        quality_min_improvement: float = 0.02,
        quality_patience: int = 3,
        quality_min_iterations: int = 2000,
        quality_max_iterations: int = 30000,
        quality_resolution: int = 128,
        quality_views: int = 6,
        estimator: QualityEstimator = None,
    ):
        self.render_fn = render_fn
        self.bg_color = bg_color
        self.output_dir = output_dir
        self.quality_interval = quality_interval
        self.quality_threshold = quality_threshold
        self.quality_min_improvement = quality_min_improvement
        self.quality_patience = quality_patience
        self.quality_min_iterations = quality_min_iterations
        self.quality_max_iterations = quality_max_iterations
        self.quality_resolution = quality_resolution
        self.quality_views = quality_views
        
        self.estimator = estimator if estimator is not None else NRQSEstimator()
        
        # Build deterministic diagnostic views
        self.diagnostic_cams = get_deterministic_views(
            cameras, 
            num_views=quality_views, 
            target_resolution=quality_resolution
        )
        
        # State tracking
        self.previous_quality = None
        self.best_quality = -float('inf')
        self.patience_counter = 0
        self.quality_history = []
        self.loss_history = []
        self.total_quality_check_time = 0.0
        
        # Create output directories & initialize files
        os.makedirs(self.output_dir, exist_ok=True)
        self.csv_path = os.path.join(self.output_dir, "quality_history.csv")
        self.config_path = os.path.join(self.output_dir, "quality_config.json")
        self._save_config()
        self._init_csv()

    def _save_config(self):
        config = {
            "quality_aware": True,
            "quality_interval": self.quality_interval,
            "quality_threshold": self.quality_threshold,
            "quality_min_improvement": self.quality_min_improvement,
            "quality_patience": self.quality_patience,
            "quality_min_iterations": self.quality_min_iterations,
            "quality_max_iterations": self.quality_max_iterations,
            "quality_resolution": self.quality_resolution,
            "quality_views": self.quality_views,
            "diagnostic_view_indices": [cam['orig_idx'] for cam in self.diagnostic_cams],
        }
        with open(self.config_path, "w") as f:
            json.dump(config, f, indent=4)

    def _init_csv(self):
        headers = [
            "iteration",
            "quality_score",
            "quality_improvement",
            "best_quality",
            "no_improvement_count",
            "decision",
            "loss",
            "active_gaussians",
            "active_ratio",
            "sharpness",
            "edge_density",
            "contrast",
            "multiview_consistency",
            "geom_regularity",
            "check_duration_sec"
        ]
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def should_check(self, iteration: int) -> bool:
        """Determines if quality evaluation should execute at this iteration."""
        if iteration == 0:
            return True
        return (iteration % self.quality_interval == 0)

    def record_loss(self, iteration: int, loss_val: float):
        """Records loss at regular training steps for loss-vs-iteration plotting."""
        self.loss_history.append({"iteration": iteration, "loss": float(loss_val)})

    def step(self, iteration: int, model, current_loss: float = None) -> str:
        """
        Executes a periodic quality check, updates quality trend, logs output,
        and determines controller decision (CONTINUE, EARLY_STOP_CONVERGED, EARLY_STOP_PATIENCE).
        
        Guaranteed to catch non-critical exceptions without crashing the main training process.
        """
        t0 = time.time()
        decision = "CONTINUE"
        
        try:
            with torch.no_grad():
                # 1. Render diagnostic views and offload to CPU for quality evaluation
                rendered_images = []
                for cam in self.diagnostic_cams:
                    rendered = self.render_fn(cam, model, self.bg_color)
                    rendered_images.append(rendered.detach().cpu())
                    
                # 2. Extract features
                g_features = extract_gaussian_features(model)
                img_features = extract_multiview_image_features(rendered_images)
                if current_loss is not None:
                    g_features["training_loss"] = float(current_loss)
                fused = fuse_quality_features(g_features, img_features)
                
                # 3. Estimate NRQS
                current_quality = self.estimator.predict(fused)
                
            # 4. Compute trends & improvements
            if self.previous_quality is None:
                improvement = 0.0
                improvement_str = "-"
            else:
                improvement = round(current_quality - self.previous_quality, 2)
                improvement_str = f"{improvement:+.2f}"
                
            # Update best score and patience
            if current_quality > self.best_quality + self.quality_min_improvement:
                self.best_quality = current_quality
                self.patience_counter = 0
            else:
                if self.previous_quality is not None and improvement < self.quality_min_improvement:
                    self.patience_counter += 1
                    
            self.previous_quality = current_quality
            
            # 5. Evaluate Early Stopping Decision Logic
            active_cnt = g_features.get("active_gaussians", 0)
            min_pts = min(200, int(g_features.get("total_gaussians", 1000) * 0.25))
            if iteration < self.quality_min_iterations:
                decision = "CONTINUE"
            elif current_quality >= self.quality_threshold and (current_loss is None or current_loss < 0.15) and active_cnt >= min_pts:
                decision = "EARLY_STOP_CONVERGED"
            elif self.patience_counter >= self.quality_patience:
                decision = "EARLY_STOP_PATIENCE"
            else:
                decision = "CONTINUE"
                
            duration = time.time() - t0
            self.total_quality_check_time += duration
            
            # 6. Structured Console Logging
            print("\n" + "=" * 45)
            print("[QUALITY ASSESSMENT CHECKPOINT]")
            print(f"Iteration:              {iteration}")
            print(f"NRQS (0-10):            {current_quality:.2f}")
            print(f"Improvement:            {improvement_str}")
            print(f"Best NRQS:              {self.best_quality:.2f}")
            print(f"No-Improvement Checks:  {self.patience_counter}/{self.quality_patience}")
            print(f"Active Gaussians:       {g_features['active_gaussians']}/{g_features['total_gaussians']} ({g_features['active_ratio']*100:.1f}%)")
            print(f"Visual Sharpness:       {fused['norm_sharpness']:.3f} | Edge: {fused['norm_edge_richness']:.3f}")
            print(f"Multi-View Consistency: {fused['norm_multiview_consistency']:.3f}")
            print(f"Check Time:             {duration:.2f}s")
            print(f"Controller Decision:    {decision}")
            print("=" * 45 + "\n")
            
            # 7. Record History and Append to CSV
            record = {
                "iteration": iteration,
                "quality_score": current_quality,
                "quality_improvement": improvement,
                "best_quality": self.best_quality,
                "no_improvement_count": self.patience_counter,
                "decision": decision,
                "loss": current_loss if current_loss is not None else 0.0,
                "active_gaussians": g_features["active_gaussians"],
                "active_ratio": g_features["active_ratio"],
                "sharpness": fused["norm_sharpness"],
                "edge_density": fused["norm_edge_richness"],
                "contrast": fused["norm_contrast"],
                "multiview_consistency": fused["norm_multiview_consistency"],
                "geom_regularity": fused["norm_geometric_regularity"],
                "check_duration_sec": duration,
            }
            self.quality_history.append(record)
            
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    record["iteration"],
                    record["quality_score"],
                    record["quality_improvement"],
                    record["best_quality"],
                    record["no_improvement_count"],
                    record["decision"],
                    record["loss"],
                    record["active_gaussians"],
                    f"{record['active_ratio']:.4f}",
                    f"{record['sharpness']:.4f}",
                    f"{record['edge_density']:.4f}",
                    f"{record['contrast']:.4f}",
                    f"{record['multiview_consistency']:.4f}",
                    f"{record['geom_regularity']:.4f}",
                    f"{record['check_duration_sec']:.2f}",
                ])
                
        except Exception as e:
            print(f"\n[QUALITY WARNING] Quality estimation encountered an error at iteration {iteration}: {e}")
            traceback.print_exc()
            print("[QUALITY WARNING] Resuming normal training loop without stopping.\n")
            decision = "CONTINUE"
            
        return decision

    def finish(self, total_training_time: float = None):
        """
        Finalizes quality tracking, writes summary statistics, and automatically generates all plots.
        """
        plots_dir = os.path.join(self.output_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        try:
            generate_all_plots(self.quality_history, self.loss_history, plots_dir)
            print(f"[QUALITY] Visual quality plots generated under {plots_dir}")
        except Exception as e:
            print(f"[QUALITY WARNING] Failed to generate plots: {e}")
            
        overhead_pct = 0.0
        if total_training_time and total_training_time > 0:
            overhead_pct = (self.total_quality_check_time / total_training_time) * 100.0
            
        summary = {
            "total_quality_checks": len(self.quality_history),
            "final_nrqs": self.quality_history[-1]["quality_score"] if self.quality_history else 0.0,
            "best_nrqs": self.best_quality if self.best_quality != -float('inf') else 0.0,
            "stopping_decision": self.quality_history[-1]["decision"] if self.quality_history else "COMPLETED",
            "total_check_time_sec": round(self.total_quality_check_time, 2),
            "total_training_time_sec": round(total_training_time, 2) if total_training_time else 0.0,
            "quality_overhead_percentage": round(overhead_pct, 2)
        }
        
        summary_path = os.path.join(self.output_dir, "quality_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=4)
        print(f"[QUALITY] Quality summary saved to {summary_path}")

    def state_dict(self) -> dict:
        """Returns serializable dictionary for checkpoint preservation."""
        return {
            "previous_quality": self.previous_quality,
            "best_quality": self.best_quality,
            "patience_counter": self.patience_counter,
            "quality_history": self.quality_history,
            "total_quality_check_time": self.total_quality_check_time,
        }

    def load_state_dict(self, state: dict):
        """Loads state dictionary from checkpoint."""
        self.previous_quality = state.get("previous_quality", None)
        self.best_quality = state.get("best_quality", -float('inf'))
        self.patience_counter = state.get("patience_counter", 0)
        self.quality_history = state.get("quality_history", [])
        self.total_quality_check_time = state.get("total_quality_check_time", 0.0)

