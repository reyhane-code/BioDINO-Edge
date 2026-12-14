# -*- coding: utf-8 -*-
"""Regenerate the three result figures from the 8-view analysis artifacts."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ROUTING_JSON = ROOT / "experiments" / "routing_calibration_validation" / "routing_validation_results_2026-12-06.json"
OUT_DIRS = [ROOT / "paper" / "sections", ROOT / "paper"]

SHORT_NAMES = [
    "Apple Scab", "Apple Black Rot", "Apple Cedar Rust", "Apple Healthy",
    "Grape Black Rot", "Grape Esca", "Grape Leaf Blight", "Grape Healthy",
    "Potato Early Blight", "Potato Late Blight", "Potato Healthy",
]

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.linewidth": 0.6,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def save(fig, name):
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(d / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    print(f"[ok] {name}.pdf/.png")


def confusion(data):
    cm = np.asarray(data["single_run"]["confusion_matrix_casc"], dtype=float)
    assert cm.shape == (11, 11)
    assert int(cm.sum()) == 9330
    pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    host = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    cross = sum(int(cm[i, j]) for i in range(11) for j in range(11) if host[i] != host[j])

    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.15, 5.25), constrained_layout=True)
    mesh = ax.pcolormesh(pct, cmap="Blues", vmin=0.0, vmax=100.0,
                         edgecolors="white", linewidth=0.6, shading="flat")
    ax.set_xlim(0, 11); ax.set_ylim(0, 11); ax.invert_yaxis()
    ax.set_aspect("equal")
    ticks = np.arange(11) + 0.5
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(SHORT_NAMES, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(SHORT_NAMES)
    ax.tick_params(axis="x", which="both", length=0, pad=4)
    ax.tick_params(axis="y", which="both", length=0, pad=5)
    ax.set_xlabel("Predicted class", labelpad=6)
    ax.set_ylabel("True class", labelpad=6)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(0.6); spine.set_color("#444444")
    for i in range(11):
        for j in range(11):
            value = pct[i, j]
            if value <= 0.0:
                continue
            ax.text(j + 0.5, i + 0.5, f"{value:.1f}", ha="center", va="center",
                    fontsize=7.8, color="white" if value > 55.0 else "#1a1a1a")
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.045, pad=0.025, aspect=28)
    cbar.set_label("Row-normalized recall (%)", fontsize=10.0, labelpad=5)
    cbar.set_ticks([0, 20, 40, 60, 80, 100])
    cbar.ax.set_yticklabels(["0", "20", "40", "60", "80", "100"])
    cbar.ax.tick_params(labelsize=8.8, length=3, width=0.6)
    cbar.outline.set_linewidth(0.6); cbar.outline.set_edgecolor("#444444")
    save(fig, "fig_confusion")
    plt.close(fig)
    print(f"    cross-species: {cross} queries ({100*cross/9330:.3f}%)")


def risk_curve(data):
    rc = data["risk_coverage"]
    series = [
        ("tier1_maxprob", "Tier-1 Mahal_cal max-prob", "#c0392b"),
        ("gate_score", "Shannon gate $\\mathcal{C}(\\mathbf{x})$", "#2471a3"),
        ("refined_conf", "Tier-2 Split-Fisher confidence", "#27ae60"),
    ]
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    for key, label, color in series:
        cov = np.asarray(rc[key]["coverage"]) * 100
        risk = np.asarray(rc[key]["risk"]) * 100
        ax.plot(cov, risk, color=color, lw=1.6,
                label=f"{label} (AURC={rc[key]['aurc_pct']:.2f}%)")
    gp = rc["gate_operating_point"]
    ax.scatter([gp["coverage_pct"]], [gp["risk_pct"]], color="black",
               zorder=5, marker="D", s=26,
               label=f"Gate @$\\tau$=0.90, nohf (cov={gp['coverage_pct']:.1f}%, risk={gp['risk_pct']:.2f}%)")
    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Selective risk (%)")
    ax.set_xlim(0, 100)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.4, loc="upper left", frameon=False)
    save(fig, "fig_risk_coverage")
    plt.close(fig)


def tau_curve(data):
    rows = data["tau_sensitivity"]["sweep_30ep"]
    taus = [r["tau"] for r in rows]
    fast = [r["fast_exit_pct"]["mean"] for r in rows]
    t1a = [r["tier1_acc_pct"]["mean"] for r in rows]
    casc = [r["cascaded_acc_pct"]["mean"] for r in rows]
    plt.rcParams.update(STYLE)
    fig, ax1 = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    ax1.plot(taus, fast, color="#2471a3", marker="o", ms=3.5, lw=1.4,
             label="Fast-exit coverage")
    ax1.set_xlabel("Routing threshold $\\tau$")
    ax1.set_ylabel("Fast-exit coverage (%)")
    ax1.set_ylim(0, 100)
    ax2 = ax1.twinx()
    ax2.plot(taus, t1a, color="#27ae60", marker="s", ms=3.5, lw=1.4,
             label="Tier-1 accepted accuracy")
    ax2.plot(taus, casc, color="#c0392b", marker="^", ms=3.5, lw=1.4,
             label="Cascaded accuracy")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(min(np.nanmin(t1a), min(casc)) - 0.5, 100.5)
    ax1.axvline(0.90, color="black", ls="--", lw=1.0, label="Deployed $\\tau$=0.90 (nohf)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="center left", frameon=False)
    ax1.grid(alpha=0.25, lw=0.5)
    save(fig, "fig_tau_sensitivity")
    plt.close(fig)


def main():
    data = json.loads(ROUTING_JSON.read_text(encoding="utf-8"))
    confusion(data)
    risk_curve(data)
    tau_curve(data)


if __name__ == "__main__":
    main()
