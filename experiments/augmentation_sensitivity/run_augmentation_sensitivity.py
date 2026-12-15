# -*- coding: utf-8 -*-
"""
Augmentation-dependence sensitivity study (reviewer response experiment).
================================================================================
Addresses the reviewer concern that the 440 augmented support vectors
(55 leaves x 8 views) are NOT statistically independent: multiple views of
the same source image are correlated pseudo-replicates, which violates the
i.i.d. assumption behind the analytical Ledoit-Wolf shrinkage intensity and
inflates the nominal N-C degrees of freedom.

Two one-factor-at-a-time sweeps over the canonical 30-episode protocol
(seed 42 + ep*17, stratified 5-shot splits, cached query embeddings):

  A. View-count sweep (30 episodes): v in {1, 2, 4, 8} views per support
     image, full augmentation pipeline. v=1 is the canonical (unaugmented)
     view; v=8 reproduces the paper's N=440 configuration. Views are nested
     prefixes of ONE seeded 8-view extraction per episode.
  B. Augmentation-type sweep (first --type-episodes episodes, 8 views):
     geometric-only (flips + rotation) vs photometric-only (ColorJitter)
     vs the full pipeline (condition views8 from sweep A).
  C. Replicate-8 control (30 episodes, no encoding cost): the canonical
     embedding tiled 8x per image (N=440 pure pseudo-replicates, zero
     within-image diversity) - isolates the effect of replication alone on
     the Ledoit-Wolf intensity.

Per condition and episode we report:
  - Ledoit-Wolf shrinkage intensity alpha (mean/min/max over the 11 classes).
    sklearn 1.9.1's lsqr solver applies LW per class in standardized space
    (StandardScaler -> ledoit_wolf -> rescale) and pools with class priors;
    the fitted object exposes covariance_ but not the intensities, so we
    replicate that exact path here to expose them.
  - condition number of the pooled within-class covariance (eig ratio of
    clf.covariance_, the matrix actually solved by lstsq)
  - inductive accuracy / macro-F1 (Fisher-LDA + text ensemble, 0.75/0.25)
  - transductive accuracy / macro-F1 (3x support / 20 anchors / tau=0.70)

Augmentation RNG is re-seeded per (episode, pass) for reproducibility.
Outputs: results/augmentation_sensitivity.json (incremental per-episode save).

Run with the project venv:
  .venv\\Scripts\\python.exe experiments\\augmentation_sensitivity\\run_augmentation_sensitivity.py
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.covariance import ledoit_wolf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in [str(_PROJECT_ROOT), str(_PROJECT_ROOT / "pipeline")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.core_math import (  # noqa: E402
    S_CAL_DEFAULT, S_SPLIT_DEFAULT, apply_healthy_cost, cascade_route,
    fit_split_mahalanobis,
)
from pipeline.data_engine import extract_norm_stats, build_augmentation_pipeline, find_healthy_indices  # noqa: E402
from pipeline.biodino_edge_pipeline import load_backbones  # noqa: E402

CACHE = _PROJECT_ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"
HERE = Path(__file__).resolve().parent
SEED = 42
K_SHOT = 5
SCALE = 20.0
W_LDA = 0.75
BETA_H = 0.70
TAU_CONF = 0.90
TRANS_DEFAULTS = dict(support_weight=3, max_anchors=20, conf_threshold=0.70)


def sample_episode(class_indices, n_classes, ep):
    """Replicates benchmark_engine.run_plantvillage_montecarlo episode splits."""
    rng = random.Random(SEED + ep * 17)
    support_indices, query_indices = [], []
    for c in range(n_classes):
        shuffled = class_indices[c].copy()
        rng.shuffle(shuffled)
        support_indices.extend(shuffled[:K_SHOT])
        query_indices.extend(shuffled[K_SHOT:])
    return support_indices, query_indices


def build_type_pipeline(mean, std, kind):
    """Augmentation variants: 'full' (paper), 'geo' (flips+rotation), 'photo' (jitter)."""
    if kind == "full":
        return build_augmentation_pipeline(mean, std)
    if kind == "geo":
        ops = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15)]
    elif kind == "photo":
        ops = [T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)]
    else:
        raise ValueError(f"unknown augmentation kind: {kind}")
    return T.Compose([T.Resize((224, 224))] + ops + [T.ToTensor(), T.Normalize(mean=mean, std=std)])


def extract_views(support_samples, models, device, n_views, kind, seed):
    """Seeded multi-view support extraction.

    View 0 is always the canonical (unaugmented) transform, views 1..n_views-1
    are stochastic passes of the selected pipeline - mirrors
    biodino_edge_pipeline.extract_support_features (which uses n_views=8,
    kind='full'). Returns (bio, dino, labels) with row order
    [img0_view0, img0_view1, ..., img1_view0, ...].
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)

    bio_mean, bio_std = extract_norm_stats(models.bioclip_transforms)
    aug_bio = build_type_pipeline(bio_mean, bio_std, kind)
    aug_dino = build_type_pipeline(models.dino_config["mean"], models.dino_config["std"], kind)

    bio_list, dino_list, lab_list = [], [], []
    with torch.no_grad():
        for image_path, class_label in support_samples:
            image = Image.open(image_path).convert("RGB")
            bio_views = [models.bioclip_transforms(image)] + [aug_bio(image) for _ in range(n_views - 1)]
            dino_views = [models.dino_transforms(image)] + [aug_dino(image) for _ in range(n_views - 1)]
            bio_list.append(F.normalize(models.bioclip_model.encode_image(torch.stack(bio_views).to(device)), dim=-1))
            dino_list.append(F.normalize(models.dino_model(torch.stack(dino_views).to(device)), dim=-1))
            lab_list.append(torch.full((n_views,), class_label, dtype=torch.long))
    return torch.cat(bio_list, dim=0), torch.cat(dino_list, dim=0), torch.cat(lab_list, dim=0)


def cond_num(cov: np.ndarray) -> float:
    eig = np.linalg.eigvalsh(np.asarray(cov, dtype=np.float64))
    return float(eig[-1] / max(eig[0], 1e-300))


def calc_fnr(pred, y, h_idx):
    dis = ~np.isin(y, h_idx)
    return float(100.0 * np.isin(pred, h_idx)[dis].sum() / dis.sum()) if dis.any() else 0.0


def evaluate_condition(s_bio, s_dino, s_y, q_bio, q_dino, q_y, text_protos, n_classes, h_idx):
    """Fit Phase-0 Split-Fisher, record block covariance diagnostics, evaluate b=0.70 & cascade."""
    res = fit_split_mahalanobis(
        s_bio, s_dino, s_y, q_bio, q_dino, text_protos, n_classes,
        s_cal=S_CAL_DEFAULT, s_split=S_SPLIT_DEFAULT, scale=SCALE, w_lda=W_LDA,
        **TRANS_DEFAULTS,
    )
    ind_p = apply_healthy_cost(res["split_ind_prob"], h_idx, BETA_H).argmax(-1)
    tr_p = apply_healthy_cost(res["split_tr_prob"], h_idx, BETA_H).argmax(-1)
    casc = cascade_route(res["t1_prob_raw"], res["split_tr_prob"], h_idx, n_classes,
                         beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True)
    casc_p = casc["casc_prob"].argmax(-1)

    return dict(
        n_support=int(len(s_y)),
        rho_bio=float(res["mb_ind"].shrinkage),
        rho_dino=float(res["md_ind"].shrinkage),
        rho_bio_tr=float(res["mb_tr"].shrinkage),
        rho_dino_tr=float(res["md_tr"].shrinkage),
        cov_cond_bio=cond_num(res["mb_ind"].covariance),
        cov_cond_dino=cond_num(res["md_ind"].covariance),
        ind_acc_pct=float(accuracy_score(q_y, ind_p) * 100),
        ind_f1_pct=float(f1_score(q_y, ind_p, average="macro", zero_division=0) * 100),
        ind_fnr_pct=calc_fnr(ind_p, q_y, h_idx),
        tr_acc_pct=float(accuracy_score(q_y, tr_p) * 100),
        tr_f1_pct=float(f1_score(q_y, tr_p, average="macro", zero_division=0) * 100),
        tr_fnr_pct=calc_fnr(tr_p, q_y, h_idx),
        casc_acc_pct=float(accuracy_score(q_y, casc_p) * 100),
        casc_f1_pct=float(f1_score(q_y, casc_p, average="macro", zero_division=0) * 100),
        casc_fnr_pct=calc_fnr(casc_p, q_y, h_idx),
        fast_exit_pct=float(100.0 * casc["fast_mask"].mean()),
    )


def aggregate(records):
    """Mean +/- population std (ddof=0), matching the paper's convention."""
    keys = [
        "rho_bio", "rho_dino", "rho_bio_tr", "rho_dino_tr",
        "cov_cond_bio", "cov_cond_dino",
        "ind_acc_pct", "ind_f1_pct", "ind_fnr_pct",
        "tr_acc_pct", "tr_f1_pct", "tr_fnr_pct",
        "casc_acc_pct", "casc_f1_pct", "casc_fnr_pct", "fast_exit_pct",
    ]
    out: Dict[str, Any] = {"n_episodes": len(records)}
    for k in keys:
        vals = np.asarray([r[k] for r in records], dtype=np.float64)
        out[k + "_mean"] = float(vals.mean())
        out[k + "_std"] = float(vals.std(ddof=0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=30, help="episodes for the view-count sweep")
    ap.add_argument("--type-episodes", type=int, default=10, help="episodes for the geo/photo type sweep")
    ap.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="1 episode, views 1/8 + geo/photo, with sanity checks")
    ap.add_argument("--out", type=str, default=str(HERE / "results" / "multiview_augmentation_sensitivity.json"))
    args = ap.parse_args()

    if args.smoke:
        args.episodes, args.type_episodes, args.views = 1, 1, [1, 8]

    t_start = time.time()
    device = torch.device(args.device)
    data = torch.load(CACHE, map_location="cpu", weights_only=True)
    bio, dino = data["bio_feats"], data["dino_feats"]
    labels = data["labels"].numpy()
    paths = data["paths"]
    class_names = data["novel_classes"]
    n_classes = len(class_names)
    h_idx = find_healthy_indices(class_names)
    bio_np, dino_np = bio.numpy(), dino.numpy()
    text_protos = data["bio_text_protos"]
    class_indices = [np.where(labels == c)[0].tolist() for c in range(n_classes)]

    print(f"[*] Cache loaded: {len(labels)} embeddings, {n_classes} classes", flush=True)
    models = load_backbones(device)
    print(f"[*] Backbones ready on {device} ({time.time() - t_start:.1f}s)", flush=True)

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    out_path = Path(args.out)
    partial: Dict[str, Any] = {}
    conditions = {}   # name -> list of per-episode records
    ep_meta = []      # per-episode diagnostics (canonical-view fidelity, timings)

    def record(name, ep, rec):
        conditions.setdefault(name, []).append(dict(ep=ep, **rec))

    for ep in range(args.episodes):
        t_ep = time.time()
        support_indices, query_indices = sample_episode(class_indices, n_classes, ep)
        s_y_cached = labels[support_indices]
        support_samples = [(paths[i], int(labels[i])) for i in support_indices]
        q_y = labels[query_indices]
        q_bio, q_dino = bio_np[query_indices], dino_np[query_indices]
        eval_args = (q_bio, q_dino, q_y, text_protos, n_classes, h_idx)

        # ---- A. view-count sweep: ONE seeded 8-view full extraction, nested prefixes ----
        n_max = max(args.views)
        bio8, dino8, lab8 = extract_views(support_samples, models, device, n_max, "full", seed=SEED + ep * 17)
        bio8_np, dino8_np = bio8.cpu().numpy(), dino8.cpu().numpy()
        lab8_np = lab8.cpu().numpy()
        assert np.array_equal(lab8_np.reshape(len(support_samples), n_max)[:, 0], s_y_cached), \
            "episode support labels disagree with cache labels"

        canon_err = float(max(
            np.abs(bio8_np.reshape(len(support_samples), n_max, -1)[:, 0, :] - bio_np[support_indices]).max(),
            np.abs(dino8_np.reshape(len(support_samples), n_max, -1)[:, 0, :] - dino_np[support_indices]).max(),
        ))
        if ep == 0:
            print(f"[check] canonical-view vs cache max abs diff: {canon_err:.3e}", flush=True)
            assert canon_err < 5e-3, "canonical extraction does not match cached embeddings"

        for v in args.views:
            sel_b = bio8_np.reshape(len(support_samples), n_max, -1)[:, :v, :].reshape(-1, 512)
            sel_d = dino8_np.reshape(len(support_samples), n_max, -1)[:, :v, :].reshape(-1, 384)
            sel_y = lab8_np.reshape(len(support_samples), n_max)[:, :v].reshape(-1)
            record(f"views{v}", ep, evaluate_condition(sel_b, sel_d, sel_y, *eval_args))

        # ---- C. replicate-8 control: canonical embedding tiled 8x (no diversity) ----
        rep_b = np.repeat(bio_np[support_indices], 8, axis=0)
        rep_d = np.repeat(dino_np[support_indices], 8, axis=0)
        rep_y = np.repeat(s_y_cached, 8)
        record("replicate8", ep, evaluate_condition(rep_b, rep_d, rep_y, *eval_args))

        # ---- B. type sweep: separate seeded 8-view extractions (geo / photo) ----
        if ep < args.type_episodes:
            for kind in ("geo", "photo"):
                bk, dk, lk = extract_views(support_samples, models, device, 8, kind, seed=SEED + ep * 17 + 1000 * (1 if kind == "geo" else 2))
                record(f"{kind}8", ep, evaluate_condition(
                    bk.cpu().numpy(), dk.cpu().numpy(), lk.cpu().numpy(), *eval_args))

        ep_meta.append(dict(ep=ep, canonical_view_max_abs_diff=canon_err,
                            episode_seconds=round(time.time() - t_ep, 1)))
        print(f"[ep {ep + 1}/{args.episodes}] views8 ind/tr/casc acc: "
              f"{conditions['views8'][-1]['ind_acc_pct']:.2f}/"
              f"{conditions['views8'][-1]['tr_acc_pct']:.2f}/"
              f"{conditions['views8'][-1]['casc_acc_pct']:.2f} | "
              f"rho_b={conditions['views8'][-1]['rho_bio']:.4f} rho_d={conditions['views8'][-1]['rho_dino']:.4f} | "
              f"{time.time() - t_ep:.1f}s (total {time.time() - t_start:.0f}s)", flush=True)

        # Incremental save so partial runs are never lost
        partial = dict(
            date="2026-12-06",
            method="Split-Fisher (512-D + 384-D, b=0.70, s_split=0.02) + Mahal_cal Cascade (tau=0.90, nohf)",
            protocol=dict(seed=SEED, seed_rule="42 + ep*17", k_shot=K_SHOT, scale=SCALE, w_lda=W_LDA,
                          beta_h=BETA_H, tau_conf=TAU_CONF, nohf=True,
                          transductive=TRANS_DEFAULTS, episodes_requested=args.episodes,
                          episodes_completed=ep + 1, type_episodes=min(args.type_episodes, ep + 1),
                          views=args.views, device=str(device), cache=str(CACHE),
                          augmentation_rng="random/numpy/torch re-seeded per (episode, pass)"),
            conditions={k: dict(per_episode=v, aggregate=aggregate(v)) for k, v in conditions.items()},
            episode_meta=ep_meta,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

    result = partial
    result["protocol"]["episodes_completed"] = args.episodes
    result["total_seconds"] = round(time.time() - t_start, 1)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== AGGREGATE (mean +/- population std) ===", flush=True)
    for name, agg in ((k, v["aggregate"]) for k, v in result["conditions"].items()):
        print(f"{name:>11} (n={agg['n_episodes']:2d}): "
              f"rho_b={agg['rho_bio_mean']:.4f} rho_d={agg['rho_dino_mean']:.4f} | "
              f"ind={agg['ind_acc_pct_mean']:.2f} | tr={agg['tr_acc_pct_mean']:.2f} | "
              f"casc={agg['casc_acc_pct_mean']:.2f} (FNR {agg['casc_fnr_pct_mean']:.2f}%)", flush=True)
    print(f"\n[SUCCESS] saved {out_path} (total {result['total_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()