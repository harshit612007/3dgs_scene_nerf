"""
Plotting and Visualization Utilities for 3D Gaussian Splatting Quality Assessment.
Generates publication-quality charts for quality progression, convergence trends,
loss history, active Gaussian curves, and controlled distortion sensitivity.
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for headless/background execution
import matplotlib.pyplot as plt
import numpy as np


def plot_quality_vs_iteration(quality_history: list, output_path: str, threshold: float = None):
    """Plots NRQS quality score progression across training iterations."""
    if not quality_history:
        return
        
    iterations = [r["iteration"] for r in quality_history]
    scores = [r["quality_score"] for r in quality_history]
    best_scores = [r["best_quality"] for r in quality_history]
    
    plt.figure(figsize=(8, 5), dpi=150)
    plt.plot(iterations, scores, marker="o", color="#1f77b4", linewidth=2.0, label="NRQS (Predicted Quality)")
    plt.plot(iterations, best_scores, linestyle="--", color="#2ca02c", alpha=0.7, label="Running Best NRQS")
    
    if threshold is not None:
        plt.axhline(y=threshold, color="#d62728", linestyle=":", linewidth=1.5, label=f"Convergence Threshold ({threshold})")
        
    plt.title("3DGS Quality Score (NRQS) vs Training Iteration", fontsize=13, fontweight="bold")
    plt.xlabel("Iteration", fontsize=11)
    plt.ylabel("NRQS (0 - 10)", fontsize=11)
    plt.ylim(0, 10.5)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_quality_improvement(quality_history: list, output_path: str, min_improvement: float = None):
    """Plots step-by-step quality improvement (delta NRQS) across iterations."""
    if len(quality_history) < 2:
        return
        
    iterations = [r["iteration"] for r in quality_history[1:]]
    improvements = [r["quality_improvement"] for r in quality_history[1:]]
    
    colors = ["#2ca02c" if imp >= 0 else "#d62728" for imp in improvements]
    
    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.bar(range(len(iterations)), improvements, color=colors, width=0.6, alpha=0.85)
    plt.xticks(range(len(iterations)), [str(it) for it in iterations], rotation=45)
    
    if min_improvement is not None:
        plt.axhline(y=min_improvement, color="#ff7f0e", linestyle="--", linewidth=1.5, label=f"Min Improvement Threshold ({min_improvement:+.2f})")
        
    plt.axhline(y=0, color="black", linewidth=0.8)
    plt.title("Quality Improvement (Δ NRQS) per Checkpoint", fontsize=13, fontweight="bold")
    plt.xlabel("Iteration", fontsize=11)
    plt.ylabel("Δ NRQS", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.3)
    if min_improvement is not None:
        plt.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_loss_vs_iteration(loss_history: list, output_path: str):
    """Plots training loss curve over iterations."""
    if not loss_history:
        return
        
    iterations = [r["iteration"] for r in loss_history]
    losses = [r["loss"] for r in loss_history]
    
    # Subsample if very dense
    if len(iterations) > 2000:
        step = len(iterations) // 2000
        iterations = iterations[::step]
        losses = losses[::step]
        
    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.plot(iterations, losses, color="#9467bd", linewidth=1.5, label="Composite Loss (0.8 L1 + 0.2 SSIM)")
    plt.title("Training Loss vs Iteration", fontsize=13, fontweight="bold")
    plt.xlabel("Iteration", fontsize=11)
    plt.ylabel("Loss", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_quality_vs_active_gaussians(quality_history: list, output_path: str):
    """Plots dual-axis comparison of active Gaussians and quality score over time."""
    if not quality_history:
        return
        
    iterations = [r["iteration"] for r in quality_history]
    scores = [r["quality_score"] for r in quality_history]
    active_ratio = [r.get("active_ratio", 0.0) * 100.0 for r in quality_history]
    
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=150)
    
    color1 = "#1f77b4"
    ax1.set_xlabel("Iteration", fontsize=11)
    ax1.set_ylabel("NRQS (0 - 10)", color=color1, fontsize=11)
    ax1.plot(iterations, scores, color=color1, marker="o", linewidth=2, label="NRQS")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_ylim(0, 10.5)
    ax1.grid(True, linestyle="--", alpha=0.3)
    
    ax2 = ax1.twinx()
    color2 = "#ff7f0e"
    ax2.set_ylabel("Active Gaussians (%)", color=color2, fontsize=11)
    ax2.plot(iterations, active_ratio, color=color2, linestyle="--", marker="s", linewidth=1.8, label="Active Gaussians %")
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(0, 105)
    
    plt.title("Quality Score and Active Gaussian Progression", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_distortion_sensitivity(distortion_results: dict, output_path: str):
    """
    Plots quality degradation across controlled distortion severity levels.
    distortion_results format:
    {
        "Pruning": {"Original": 8.0, "Mild": 6.8, "Moderate": 4.5, "Severe": 2.1},
        "Position Perturbation": {...},
        ...
    }
    """
    if not distortion_results:
        return
        
    plt.figure(figsize=(9, 5.5), dpi=150)
    severities = ["Original", "Mild", "Moderate", "Severe"]
    markers = ["o", "s", "^", "D", "v"]
    
    for i, (dist_name, scores_by_sev) in enumerate(distortion_results.items()):
        vals = [scores_by_sev.get(sev, 0.0) for sev in severities]
        marker = markers[i % len(markers)]
        plt.plot(severities, vals, marker=marker, linewidth=2.0, label=dist_name)
        
    plt.title("3DGS Quality (NRQS) Sensitivity to Controlled Distortions", fontsize=13, fontweight="bold")
    plt.xlabel("Distortion Severity", fontsize=11)
    plt.ylabel("Predicted NRQS (0 - 10)", fontsize=11)
    plt.ylim(0, 10.5)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_all_plots(quality_history: list, loss_history: list, output_dir: str, threshold: float = None, min_improvement: float = None):
    """Generates all standard training plots into the target directory."""
    os.makedirs(output_dir, exist_ok=True)
    if quality_history:
        plot_quality_vs_iteration(quality_history, os.path.join(output_dir, "quality_vs_iteration.png"), threshold)
        plot_quality_improvement(quality_history, os.path.join(output_dir, "quality_improvement.png"), min_improvement)
        plot_quality_vs_active_gaussians(quality_history, os.path.join(output_dir, "quality_vs_active_gaussians.png"))
    if loss_history:
        plot_loss_vs_iteration(loss_history, os.path.join(output_dir, "loss_vs_iteration.png"))

