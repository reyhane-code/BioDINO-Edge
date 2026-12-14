# -*- coding: utf-8 -*-
"""
Generate the post-hoc explainability figure (frozen DINOv2 CLS attention vs.
Fisher decision attribution of the deployed Tier-2 LDA) and Expected
Calibration Error (ECE) reliability diagrams for BioDINO-Edge.
"""

import os, sys, random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.cm as cm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import timm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from torchvision import transforms as T

_curr = Path(__file__).resolve().parent if "__file__" in locals() else Path(".").resolve()
PROJECT_ROOT = _curr if (_curr / "paper").exists() else _curr.parent
PAPER_DIR = PROJECT_ROOT / "paper"
DOCS_ASSETS = PROJECT_ROOT / "docs" / "assets"
CACHE_DIR = PROJECT_ROOT / "cache_artifacts"
PAPER_DIR.mkdir(exist_ok=True)
DOCS_ASSETS.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Running on device: {DEVICE}")

# -----------------------------------------------------------------------------
# 1. Visual Saliency Maps via DINOv2 Self-Attention
# -----------------------------------------------------------------------------
def generate_saliency_figures():
    """Frozen-encoder attention vs. post-hoc Fisher decision attribution.

    The encoders are never modified by the LDA. Row (b) shows the raw DINOv2
    last-block CLS attention; row (c) shows a post-hoc linear attribution of
    the deployed Tier-2 decision: L2-normalized last-block patch tokens of both
    encoders projected onto the target-vs-healthy contrast direction of the
    canonical 896-D Fisher-LDA (8-view augmented support, seed-42 split),
    averaged after bicubic upsampling, ReLU'd and min-max normalized per image.
    BioCLIP tokens pass through ln_post and the visual projection so that the
    attribution lives in the deployed 512-D feature space.
    Badges report the measured Shannon gate confidence and resulting routing.
    """
    import json
    import sys
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from pipeline.core_math import (
        S_CAL_DEFAULT, S_SPLIT_DEFAULT, apply_healthy_cost, cascade_route,
        fit_split_mahalanobis,
    )
    from pipeline.data_engine import load_plantvillage
    from pipeline.biodino_edge_pipeline import load_backbones, extract_support_features

    print("\n[*] Loading canonical support split and deployed Split-Fisher...")
    cdata = torch.load(CACHE_DIR / "pv_novel_embeddings.pt", map_location="cpu", weights_only=True)
    class_names = cdata["novel_classes"]
    text_protos = cdata["bio_text_protos"]
    n_classes = len(class_names)
    healthy_idx = [i for i, name in enumerate(class_names) if "healthy" in name.lower()]

    models = load_backbones(DEVICE)
    support_samples, query_samples, _, _ = load_plantvillage(PROJECT_ROOT / "plantvillage", k_shot=5, seed=42)
    s_bio, s_dino, s_y_t = extract_support_features(support_samples, models, device=DEVICE)
    s_bio, s_dino, s_y_t = s_bio.cpu(), s_dino.cpu(), s_y_t.cpu()
    # Fit Split-Fisher transductively on canonical PV query split first so attribution reflects deployed Tier-2
    path_to_idx = {os.path.basename(p): i for i, p in enumerate(cdata["paths"])}
    qi = [path_to_idx[os.path.basename(p)] for p, _ in query_samples]
    sp0 = fit_split_mahalanobis(
        s_bio, s_dino, s_y_t, cdata["bio_feats"][qi], cdata["dino_feats"][qi],
        text_protos, n_classes, support_weight=3, max_anchors=20, conf_threshold=0.70,
        s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT,
    )
    md_tr, mb_tr = sp0["md_tr"], sp0["mb_tr"]

    # DINOv2 last-block attention capture (frozen encoder; LDA never touches it)
    last_block = models.dino_model.blocks[-1]
    captured_attn = []

    def custom_forward(x, attn_mask=None, is_causal=False):
        B, N, C = x.shape
        qkv = last_block.attn.qkv(x).reshape(B, N, 3, last_block.attn.num_heads, last_block.attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = last_block.attn.q_norm(q), last_block.attn.k_norm(k)
        q = q * last_block.attn.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        captured_attn.append(attn.detach().cpu())
        x = (attn @ v).transpose(1, 2).reshape(B, N, last_block.attn.attn_dim)
        x = last_block.attn.norm(x)
        x = last_block.attn.proj(x)
        return x

    last_block.attn.forward = custom_forward

    # BioCLIP last-block patch tokens (pre ln_post; L2-normalized below)
    captured_bio = []

    def bio_hook(module, args, output):
        captured_bio.append(output.detach().cpu())

    models.bioclip_model.visual.transformer.resblocks[-1].register_forward_hook(bio_hook)

    short_names = ["Apple Scab", "Apple Black Rot", "Apple Cedar Rust", "Apple Healthy",
                   "Grape Black Rot", "Grape Esca", "Grape Leaf Blight", "Grape Healthy",
                   "Potato Early Blight", "Potato Late Blight", "Potato Healthy"]

    pv_color = PROJECT_ROOT / "plantvillage" / "plantvillage dataset" / "color"
    pd_dir = PROJECT_ROOT / "pipeline" / "plantdoc_samples"

    # 4 cases: 2 PlantVillage (lab) + 2 PlantDoc (field, cross-domain queries
    # attributed against the corresponding PlantVillage class prototypes).
    cases = [
        {"img": sorted(list((pv_color / "Apple___Cedar_apple_rust").glob("*.JPG")) + list((pv_color / "Apple___Cedar_apple_rust").glob("*.jpg")))[8],
         "title": "Apple Cedar Rust", "intended": 2, "healthy": 3},
        {"img": sorted(list((pv_color / "Apple___Black_rot").glob("*.JPG")) + list((pv_color / "Apple___Black_rot").glob("*.jpg")))[18],
         "title": "Apple Black Rot", "intended": 1, "healthy": 3},
        {"img": pd_dir / "apple_rust_leaf_10.jpg",
         "title": "Apple Cedar Rust", "intended": 2, "healthy": 3},
        {"img": pd_dir / "grape_leaf_black_rot_4.jpg",
         "title": "Grape Black Rot", "intended": 4, "healthy": 7},
    ]

    maps, diagnostics = [], []
    for c in cases:
        pil_img = Image.open(c["img"]).convert("RGB")
        rgb_np = np.array(pil_img.resize((224, 224))) / 255.0
        dino_x = models.dino_transforms(pil_img).unsqueeze(0).to(DEVICE)
        bio_x = models.bioclip_transforms(pil_img).unsqueeze(0).to(DEVICE)

        captured_attn.clear()
        captured_bio.clear()
        with torch.no_grad():
            feats = models.dino_model.forward_features(dino_x)
            f_dino = F.normalize(models.dino_model.forward_head(feats), dim=-1).cpu()
            f_bio = F.normalize(models.bioclip_model.encode_image(bio_x), dim=-1).cpu()

        # Tier-1 Mahal_cal + beta_h=0.70 + nohf gate (tau=0.90) and Tier-2 Split-Fisher
        with torch.no_grad():
            pass
        sp_q = fit_split_mahalanobis(
            s_bio, s_dino, s_y_t, f_bio, f_dino, text_protos, n_classes,
            support_weight=3, max_anchors=20, conf_threshold=None,
            s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT,
        )
        # Re-score using transductive canonical weights md_tr/mb_tr:
        from pipeline.core_math import score_mahalanobis
        ld1 = score_mahalanobis(sp0["md_ind"], f_dino.numpy(), S_CAL_DEFAULT)
        t1_raw = F.softmax(torch.from_numpy(ld1).float(), dim=-1).numpy()
        pd2 = F.softmax(torch.from_numpy(score_mahalanobis(md_tr, f_dino.numpy(), S_SPLIT_DEFAULT)).float(), dim=-1).numpy()
        pb2 = F.softmax(torch.from_numpy(score_mahalanobis(mb_tr, f_bio.numpy(), S_SPLIT_DEFAULT)).float(), dim=-1).numpy()
        txt2 = F.softmax(20.0 * (f_bio @ text_protos.t()), dim=-1).numpy()
        split_raw = 0.75 * (0.65 * pb2 + 0.35 * pd2) + 0.25 * txt2
        rt = cascade_route(t1_raw, split_raw, healthy_idx, n_classes, beta_h=0.70, tau_conf=0.90, nohf=True)
        conf = float(rt["conf1"][0])
        tier = 1 if bool(rt["fast_mask"][0]) else 2
        pred = int(rt["casc_prob"][0].argmax())

        # (b) Frozen DINOv2 CLS attention (head-averaged, last block)
        attn = captured_attn[0]
        cls_attn = attn[0, :, 0, 1:].mean(dim=0).reshape(16, 16).numpy()
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
        attn_up = F.interpolate(torch.tensor(cls_attn)[None, None], size=(224, 224),
                                mode="bicubic", align_corners=False)[0, 0].numpy()
        attn_up = np.clip(attn_up, 0.0, 1.0)

        # (c) Post-hoc Split-Fisher decision attribution: contrast direction of
        # 512-D BioCLIP (0.65) and 384-D DINOv2 (0.35) transductive Mahalanobis heads.
        w_bio = mb_tr.A[:, pred] - mb_tr.A[:, c["healthy"]]
        w_dino = md_tr.A[:, pred] - md_tr.A[:, c["healthy"]]
        pd_tok = F.normalize(feats[0, 1:, :], dim=-1).cpu().numpy()
        m_dino = (pd_tok @ w_dino).reshape(16, 16)
        bt = captured_bio[0]
        if bt.dim() == 3 and bt.shape[0] == 1:
            bt = bt[0]
        elif bt.dim() == 3 and bt.shape[1] == 1:
            bt = bt[:, 0]
        pb_tok = bt[1:, :].to(models.bioclip_model.visual.ln_post.weight.device)
        with torch.no_grad():
            pb_tok = models.bioclip_model.visual.ln_post(pb_tok)
            if models.bioclip_model.visual.proj is not None:
                pb_tok = pb_tok @ models.bioclip_model.visual.proj
        pb_tok = F.normalize(pb_tok, dim=-1).cpu().numpy()
        m_bio = (pb_tok @ w_bio).reshape(14, 14)
        m_dino_up = F.interpolate(torch.tensor(m_dino)[None, None].float(), size=(224, 224),
                                  mode="bicubic", align_corners=False)[0, 0].numpy()
        m_bio_up = F.interpolate(torch.tensor(m_bio)[None, None].float(), size=(224, 224),
                                 mode="bicubic", align_corners=False)[0, 0].numpy()
        fisher = np.maximum(0.35 * m_dino_up + 0.65 * m_bio_up, 0.0)
        fisher = (fisher - fisher.min()) / (fisher.max() - fisher.min() + 1e-8)

        maps.append({"rgb": rgb_np, "attn": attn_up, "fisher": fisher,
                     "conf": conf, "tier": tier, "pred": pred})
        diagnostics.append({
            "image": str(c["img"]), "title": c["title"],
            "gate_confidence": round(conf, 4), "routed_tier": tier,
            "split_fisher_predicted_class": short_names[pred],
            "intended_class": short_names[c["intended"]],
            "contrast": f"{short_names[pred]} vs {short_names[c['healthy']]}",
        })
        print(f"  [{c['title']}] C(x)={conf:.3f} -> Tier-{tier} | Pred: {short_names[pred]}")

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    fig = plt.figure(figsize=(10.4, 7.9), dpi=300)
    gs = gridspec.GridSpec(nrows=3, ncols=4, figure=fig,
                           left=0.125, right=0.985, top=0.865, bottom=0.155,
                           wspace=0.035, hspace=0.055)
    axes = np.empty((3, 4), dtype=object)
    for r in range(3):
        for col in range(4):
            axes[r, col] = fig.add_subplot(gs[r, col])
    fig.canvas.draw()

    # Dataset regime labels (source dataset, not routing; routing is per-column)
    center_lab = (axes[0, 0].get_position().x0 + axes[0, 1].get_position().x1) / 2.0
    center_field = (axes[0, 2].get_position().x0 + axes[0, 3].get_position().x1) / 2.0
    fig.text(center_lab, 0.955, "Laboratory Benchmark (PlantVillage)", ha="center", va="center",
             fontsize=9.0, fontweight="bold", color="#1b5e20")
    fig.text(center_field, 0.955, "In-the-Wild Field Queries (PlantDoc)", ha="center", va="center",
             fontsize=9.0, fontweight="bold", color="#0d47a1")
    div_x = (axes[0, 1].get_position().x1 + axes[0, 2].get_position().x0) / 2.0
    fig.add_artist(Line2D([div_x, div_x], [axes[2, 0].get_position().y0 - 0.075, 0.925],
                          transform=fig.transFigure, color="#777777", linestyle="--",
                          linewidth=1.2, alpha=0.8))

    row_labels = [
        "(a) Input Query Leaf\n[RGB Observation]",
        "(b) Frozen DINOv2\nCLS Attention",
        "(c) Fisher Decision\nAttribution (Post-hoc)",
    ]
    for row_idx, label in enumerate(row_labels):
        axes[row_idx, 0].set_ylabel(label, fontsize=9.0, fontweight="bold",
                                    labelpad=10, rotation=90, va="center", linespacing=1.18)

    im_heat = None
    for col_idx, (c, m) in enumerate(zip(cases, maps)):
        axes[0, col_idx].set_title(c["title"], fontsize=9.4, fontweight="bold", pad=6)
        axes[0, col_idx].imshow(m["rgb"])
        im_heat = axes[1, col_idx].imshow(m["attn"], cmap="turbo", vmin=0, vmax=1)
        heat = plt.get_cmap("turbo")(m["fisher"])[:, :, :3]
        axes[2, col_idx].imshow(0.52 * m["rgb"] + 0.48 * heat)
        for r in range(3):
            axes[r, col_idx].set_xticks([])
            axes[r, col_idx].set_yticks([])

        badge = rf"$\mathcal{{C}}(\mathbf{{x}})$ = {m['conf']:.2f} $\to$ Tier-{m['tier']}"
        if m["pred"] != c["intended"]:
            badge += "\n" + f"LDA: {short_names[m['pred']]}"
        axes[2, col_idx].text(0.5, -0.13, badge, transform=axes[2, col_idx].transAxes,
                              ha="center", va="top", fontsize=8.0, fontweight="bold",
                              color="#1b5e20" if m["tier"] == 1 else "#0d47a1", linespacing=1.24,
                              bbox=dict(boxstyle="round,pad=0.32",
                                        facecolor="#e8f5e9" if m["tier"] == 1 else "#e3f2fd",
                                        edgecolor="#388e3c" if m["tier"] == 1 else "#1976d2",
                                        linewidth=1.0))

    for r in range(3):
        for col in range(4):
            for spine in axes[r, col].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#333333")
                spine.set_linewidth(0.85)

    cbar_ax = fig.add_axes([0.31, 0.025, 0.38, 0.015])
    cb = fig.colorbar(im_heat, cax=cbar_ax, orientation="horizontal")
    cb.set_label("Normalized Map Intensity [0, 1] (per-map min\u2013max)", fontsize=8.4, fontweight="bold", labelpad=3)
    cb.ax.tick_params(labelsize=7.5)

    pdf_path = PAPER_DIR / "fig_saliency.pdf"
    png_path = PAPER_DIR / "fig_saliency.png"
    docs_png = DOCS_ASSETS / "fig_saliency.png"
    web_png = PROJECT_ROOT / "web" / "public" / "figures" / "fig_saliency.png"

    plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.savefig(docs_png, bbox_inches="tight", dpi=300)
    if web_png.parent.exists():
        plt.savefig(web_png, bbox_inches="tight", dpi=300)
    plt.close()

    diag_path = PAPER_DIR / "fig_saliency_diagnostics.json"
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump({"protocol": "canonical seed-42 5-shot split, 8-view augmented support (N=440), "
                               "Split-Backbone Mahalanobis (512-D BioCLIP + 384-D DINOv2, s_split=0.02, 0.65/0.35), "
                               "Tier-1 Mahal_cal (s_cal=0.0438), beta_h=0.70, tau=0.90, nohf",
                   "cases": diagnostics}, f, indent=2, ensure_ascii=False)

    print(f"  [+] Attribution figures saved:")
    print(f"      - {pdf_path}")
    print(f"      - {png_path}")
    print(f"      - {docs_png}")
    print(f"      - {diag_path}")

# -----------------------------------------------------------------------------
# 2. Expected Calibration Error (ECE) & Reliability Diagrams
# -----------------------------------------------------------------------------
def compute_ece(probs, targets, n_bins=10):
    """
    Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
    probs: (N, C) numpy array of predicted posteriors
    targets: (N,) numpy array of ground truth integer labels
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_data = []

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        
        if np.sum(in_bin) > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            abs_diff = np.abs(acc_in_bin - conf_in_bin)
            ece += abs_diff * prop_in_bin
            mce = max(mce, abs_diff)
            bin_data.append({
                "bin_idx": i,
                "bin_lower": float(bin_boundaries[i]),
                "bin_upper": float(bin_boundaries[i + 1]),
                "count": int(np.sum(in_bin)),
                "accuracy": float(acc_in_bin),
                "confidence": float(conf_in_bin),
                "gap": float(abs_diff)
            })
        else:
            bin_data.append({
                "bin_idx": i,
                "bin_lower": float(bin_boundaries[i]),
                "bin_upper": float(bin_boundaries[i + 1]),
                "count": 0,
                "accuracy": 0.0,
                "confidence": (bin_boundaries[i] + bin_boundaries[i + 1]) / 2.0,
                "gap": 0.0
            })

    return ece * 100.0, mce * 100.0, bin_data

def generate_calibration_figures():
    import json
    routing_json = PROJECT_ROOT / "experiments" / "routing_calibration_validation" / "routing_validation_results_2026-12-06.json"
    print(f"\n[*] Loading 8-view Calibration Audit from {routing_json.name}...")
    rdata = json.loads(routing_json.read_text(encoding="utf-8"))
    cal_data = rdata["calibration"]
    uncal_stats = cal_data["tier1_raw_unscaled"]["full_equal_width"]
    t1cal_stats = cal_data["tier1_mahal_cal"]["full_equal_width"]
    casc_stats = cal_data["cascaded_b070_t090_nohf"]["full_equal_width"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    def draw_panel(ax, stats, title, bar_col, edge_col, lbl):
        bins = stats["bins"]
        centers = np.array([(b["lower"] + b["upper"]) / 2.0 for b in bins])
        accs = np.array([b["accuracy"] if b["accuracy"] is not None else 0.0 for b in bins])
        confs = np.array([b["confidence"] if b["confidence"] is not None else c for b, c in zip(bins, centers)])
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration", linewidth=1.5)
        ax.bar(centers, accs, width=0.08, color=bar_col, alpha=0.68, edgecolor=edge_col, label=lbl)
        ax.bar(centers, np.abs(accs - confs), bottom=np.minimum(accs, confs),
               width=0.08, color="#95a5a6", alpha=0.45, hatch="//", edgecolor="#7f8c8d", label="Calibration Gap")
        ax.set_title(f"{title}\nECE = {stats['ece_pct']:.2f}% | MCE = {stats['mce_pct']:.2f}%", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Confidence", fontsize=10, fontweight="bold")
        ax.set_ylabel("Empirical Accuracy", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5)

    draw_panel(axes[0], uncal_stats, "(a) Uncalibrated Tier-1 Mahalanobis (s=1.0)", "#e74c3c", "#c0392b", "Outputs (Acc)")
    draw_panel(axes[1], t1cal_stats, "(b) Calibrated Tier-1 Mahal_cal (s_cal=0.0438)", "#2ecc71", "#27ae60", "BioDINO-Edge (Acc)")

    plt.tight_layout()
    pdf_path = PAPER_DIR / "fig_calibration.pdf"
    png_path = PAPER_DIR / "fig_calibration.png"
    docs_png = DOCS_ASSETS / "fig_calibration.png"
    sections_pdf = PAPER_DIR / "sections" / "fig_calibration.pdf"

    plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.savefig(docs_png, bbox_inches="tight", dpi=300)
    if sections_pdf.parent.exists():
        plt.savefig(sections_pdf, bbox_inches="tight", dpi=300)
    plt.close()

    print(f"  [+] Calibration figures saved: {pdf_path}, {sections_pdf}")
    return {
        "uncalibrated_tier1_mahal": {"ece_pct": round(uncal_stats["ece_pct"], 2), "mce_pct": round(uncal_stats["mce_pct"], 2)},
        "calibrated_tier1_mahal": {"ece_pct": round(t1cal_stats["ece_pct"], 2), "mce_pct": round(t1cal_stats["mce_pct"], 2)},
        "cascaded_b070_t090_nohf": {"ece_pct": round(casc_stats["ece_pct"], 2), "mce_pct": round(casc_stats["mce_pct"], 2)},
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--saliency-only", action="store_true",
                        help="Regenerate only the attribution figure (skip the legacy ECE panel).")
    args = parser.parse_args()
    generate_saliency_figures()
    if args.saliency_only:
        sys.exit(0)
    calib_stats = generate_calibration_figures()

    # Update biodino_edge_results.json
    res_path = PROJECT_ROOT / "biodino_edge_results.json"
    if res_path.exists():
        import json
        with open(res_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "plantvillage" in data:
            data["plantvillage"]["calibration"] = calib_stats
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[*] Updated {res_path} with ECE calibration metrics.")
