# -*- coding: utf-8 -*-
"""Comprehensive 8-view PlantVillage extraction for method-consistent analyses.

For each of the 30 canonical episodes, this script:
  * draws 5 support leaves per class and expands them to 8 augmented views;
  * extracts BioCLIP (512-D) and DINOv2 (384-D) support features;
  * scores the cached single-view query features with
      - Tier-1 DINOv2 prototypes,
      - BioCLIP visual prototypes (+ text prior),
      - text-only prototypes,
      - static BioCLIP/DINOv2 logit blend,
      - regularized Fisher-LDA on 896-D, 512-D, and 384-D spaces,
      - transductive recalibration for each Fisher space,
      - inductive and transductive two-tier cascades;
  * saves per-episode support features, predictions, probabilities, and
    Tier-1 confidence scores so that all downstream tables/figures can be
    recomputed without another feature-extraction pass.

Outputs:
  experiments/paper_rerun/results/augmented_full_2026-12-02/query.pt
  experiments/paper_rerun/results/augmented_full_2026-12-02/episodes/epXX.pt
  experiments/paper_rerun/results/augmented_full_2026-12-02/summary.json
"""

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from biodino_edge_pipeline import load_backbones  # noqa: E402
from data_engine import build_augmentation_pipeline, extract_norm_stats  # noqa: E402
from core_math import (  # noqa: E402
    calculate_shannon_confidence, compute_class_prototypes,
    compute_fisher_ensemble_probs, fit_fisher_lda, refine_transductive,
)

N_VIEWS = 8
SEED = 42
N_EPISODES = 30
CACHE = ROOT / "cache_artifacts" / "pv_novel_embeddings.pt"
OUT_DIR = Path(__file__).resolve().parent / "results" / "augmented_full_2026-12-02"
EP_DIR = OUT_DIR / "episodes"
SUMMARY = OUT_DIR / "summary.json"

SCALE = 20.0
W_LDA = 0.75
TAU = 0.35


class Extractor:
    def __init__(self, models, device):
        self.models = models
        self.device = device
        self.aug_bio = build_augmentation_pipeline(*extract_norm_stats(models.bioclip_transforms))
        self.aug_dino = build_augmentation_pipeline(models.dino_config["mean"],
                                                   models.dino_config["std"])

    def views_batched(self, paths, tag=""):
        bio_views, dino_views = [], []
        t0 = time.time()
        for i, p in enumerate(paths):
            torch.manual_seed(SEED + 10_000 + i)
            img = Image.open(p).convert("RGB")
            b_views = [self.models.bioclip_transforms(img)]
            d_views = [self.models.dino_transforms(img)]
            for _ in range(N_VIEWS - 1):
                b_views.append(self.aug_bio(img))
                d_views.append(self.aug_dino(img))
            bio_views.extend(b_views)
            dino_views.extend(d_views)
        bio_out, dino_out = [], []
        with torch.no_grad():
            for i in range(0, len(bio_views), 32):
                b = torch.stack(bio_views[i:i + 32]).to(self.device)
                d = torch.stack(dino_views[i:i + 32]).to(self.device)
                bio_out.append(F.normalize(self.models.bioclip_model.encode_image(b), dim=-1).cpu())
                dino_out.append(F.normalize(self.models.dino_model(d), dim=-1).cpu())
        print(f"    [{tag}] {len(paths)} leaves x{N_VIEWS} views in {time.time()-t0:.0f}s", flush=True)
        return torch.cat(bio_out), torch.cat(dino_out)


def score_full(sup_bio, sup_dino, sup_y, q_bio, q_dino, n_classes, text_protos,
               support_weight=3, max_anchors=20, conf_threshold=0.70,
               scale=SCALE, w_lda=W_LDA, tau=TAU):
    s_bio = sup_bio.numpy() if isinstance(sup_bio, torch.Tensor) else sup_bio
    s_dino = sup_dino.numpy() if isinstance(sup_dino, torch.Tensor) else sup_dino
    s_joint = np.concatenate([s_bio, s_dino], axis=-1)

    W896, b896, _ = fit_fisher_lda(s_joint, sup_y, device="cpu")
    W512, b512, _ = fit_fisher_lda(s_bio, sup_y, device="cpu")
    W384, b384, _ = fit_fisher_lda(s_dino, sup_y, device="cpu")

    q_bio_t = torch.as_tensor(q_bio, dtype=torch.float32)
    q_dino_t = torch.as_tensor(q_dino, dtype=torch.float32)
    q_joint_t = torch.cat([q_bio_t, q_dino_t], dim=-1)
    sup_bio_t = torch.as_tensor(s_bio, dtype=torch.float32)
    sup_dino_t = torch.as_tensor(s_dino, dtype=torch.float32)
    sup_y_t = torch.as_tensor(sup_y, dtype=torch.long)

    # Tier-1 DINOv2 prototypes
    dino_protos = compute_class_prototypes(sup_dino_t, sup_y_t, n_classes)
    t1_logits = scale * (q_dino_t @ dino_protos.t())
    t1_prob = F.softmax(t1_logits, dim=-1)
    conf1 = calculate_shannon_confidence(t1_prob, n_classes)
    pred1 = t1_prob.argmax(-1).numpy()

    # BioCLIP visual prototypes + text prior
    bio_vis = compute_class_prototypes(sup_bio_t, sup_y_t, n_classes)
    bio_protos = F.normalize(0.80 * bio_vis + 0.20 * text_protos, dim=-1)
    bio_logits = scale * (q_bio_t @ bio_protos.t())
    bio_prob = F.softmax(bio_logits, dim=-1)
    pred_bio = bio_prob.argmax(-1).numpy()

    # Text-only prototypes
    text_logits = scale * (q_bio_t @ text_protos.t())
    text_prob = F.softmax(text_logits, dim=-1)
    pred_text = text_prob.argmax(-1).numpy()

    # Static logit blend
    blend_logits = 0.65 * bio_logits + 0.35 * t1_logits
    blend_prob = F.softmax(blend_logits, dim=-1)
    pred_blend = blend_prob.argmax(-1).numpy()

    # Fisher ensembles on 896/512/384
    out: Dict[str, Any] = {}
    for tag, W, b, s_space, q_space in (
        ("896", W896, b896, s_joint, q_joint_t),
        ("512", W512, b512, s_bio, q_bio_t),
        ("384", W384, b384, s_dino, q_dino_t),
    ):
        ind_prob, _, txt_p = compute_fisher_ensemble_probs(
            fisher_weights=W, fisher_biases=b, joint_features=q_space,
            bioclip_features=q_bio_t, text_prototypes=text_protos,
            scale=scale, w_lda=w_lda, device="cpu")
        ind_pred = ind_prob.argmax(-1).numpy()
        tr_pred, tr_prob, _ = refine_transductive(
            support_features=s_space, support_labels=sup_y, query_features=q_space,
            initial_preds=ind_pred, confidences=ind_prob.max(-1).values, text_prob=txt_p,
            n_classes=n_classes, support_weight=support_weight, max_anchors=max_anchors,
            conf_threshold=conf_threshold, device="cpu", w_lda=w_lda)
        out[f"ind{tag}"] = (ind_pred, ind_prob, txt_p)
        out[f"tr{tag}"] = (tr_pred, tr_prob)

    deep = (conf1 < tau).numpy()
    pred_ind = out["ind896"][0]
    pred_tr = out["tr896"][0]
    casc_ind = pred1.copy(); casc_ind[deep] = pred_ind[deep]
    casc_tr = pred1.copy(); casc_tr[deep] = pred_tr[deep]

    return {
        "pred1": pred1, "prob1": t1_prob, "conf1": conf1,
        "pred_bio": pred_bio, "prob_bio": bio_prob,
        "pred_text": pred_text, "prob_text": text_prob,
        "pred_blend": pred_blend, "prob_blend": blend_prob,
        "pred_ind896": out["ind896"][0], "prob_ind896": out["ind896"][1], "text_p896": out["ind896"][2],
        "pred_tr896": out["tr896"][0], "prob_tr896": out["tr896"][1],
        "pred_ind512": out["ind512"][0], "prob_ind512": out["ind512"][1], "text_p512": out["ind512"][2],
        "pred_tr512": out["tr512"][0], "prob_tr512": out["tr512"][1],
        "pred_ind384": out["ind384"][0], "prob_ind384": out["ind384"][1], "text_p384": out["ind384"][2],
        "pred_tr384": out["tr384"][0], "prob_tr384": out["tr384"][1],
        "pred_casc_ind": casc_ind, "pred_casc_tr": casc_tr,
        "fast_exit_pct": float((~deep).mean() * 100),
    }


def m(pred, y):
    return float(accuracy_score(y, pred) * 100), float(f1_score(y, pred, average="macro", zero_division=0) * 100)


def fnr(pred, y, healthy_idx):
    dis = ~np.isin(y, list(healthy_idx))
    if not dis.any():
        return 0.0
    return float(np.isin(pred[dis], list(healthy_idx)).mean() * 100)


def summarize(values):
    a = np.asarray(values, dtype=float)
    s = a.std(ddof=1) if len(a) > 1 else 0.0
    return {"mean": float(a.mean()), "std": float(s),
            "ci95": [float(a.mean() - 1.96 * s / np.sqrt(len(a))),
                     float(a.mean() + 1.96 * s / np.sqrt(len(a)))],
            "min": float(a.min()), "max": float(a.max()), "n": int(len(a))}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] device={device}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EP_DIR.mkdir(parents=True, exist_ok=True)

    models = load_backbones(device)
    ex = Extractor(models, device)

    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    classes = cache["novel_classes"]
    n_classes = len(classes)
    text_protos = cache["bio_text_protos"]
    all_bio = cache["bio_feats"].numpy()
    all_dino = cache["dino_feats"].numpy()
    all_y = cache["labels"].numpy()
    paths = cache["paths"]
    healthy_idx = [i for i, c in enumerate(classes) if "healthy" in c.lower()]

    torch.save({"bio": all_bio, "dino": all_dino, "labels": all_y,
                "paths": paths, "classes": classes, "text_protos": text_protos,
                "healthy_idx": healthy_idx}, OUT_DIR / "query.pt")
    print(f"[PV] {len(paths)} images, {n_classes} classes, healthy={healthy_idx}", flush=True)

    buckets = {}
    per_episode = []
    done = set()
    if SUMMARY.exists():
        try:
            prev = json.loads(SUMMARY.read_text(encoding="utf-8"))
            per_episode = prev.get("per_episode", [])
            done = {int(r["ep"]) for r in per_episode}
            for row in per_episode:
                for k, v in row.items():
                    if k != "ep":
                        buckets.setdefault(k, []).append(v)
            print(f"[resume] {len(done)} episodes already complete", flush=True)
        except Exception as exc:
            print(f"[resume] could not load previous summary: {exc}", flush=True)

    for ep in range(N_EPISODES):
        if ep in done:
            print(f"  [skip] ep{ep:02d} already saved", flush=True)
            continue
        rng = random.Random(SEED + ep * 17)
        sup_idx, qry_idx = [], []
        for c in range(n_classes):
            c_idx = np.where(all_y == c)[0].tolist()
            rng.shuffle(c_idx)
            sup_idx.extend(c_idx[:5])
            qry_idx.extend(c_idx[5:])

        sup_paths = [paths[i] for i in sup_idx]
        sb, sd = ex.views_batched(sup_paths, f"PV-ep{ep:02d}-support")
        sy = np.repeat(all_y[sup_idx], N_VIEWS)
        res = score_full(sb, sd, sy, all_bio[qry_idx], all_dino[qry_idx], n_classes, text_protos)
        qy = all_y[qry_idx]

        row: Dict[str, Any] = {"ep": ep}
        for key, pred in (
            ("tier1", res["pred1"]),
            ("dino_only", res["pred1"]),
            ("bio_only", res["pred_bio"]),
            ("text_only", res["pred_text"]),
            ("static_blend", res["pred_blend"]),
            ("fisher896_ind", res["pred_ind896"]),
            ("fisher896_tr", res["pred_tr896"]),
            ("fisher512_ind", res["pred_ind512"]),
            ("fisher512_tr", res["pred_tr512"]),
            ("fisher384_ind", res["pred_ind384"]),
            ("fisher384_tr", res["pred_tr384"]),
            ("cascaded_ind", res["pred_casc_ind"]),
            ("cascaded_tr", res["pred_casc_tr"]),
        ):
            acc, f1 = m(pred, qy)
            row[f"{key}_acc"] = acc
            row[f"{key}_f1"] = f1
        row["fnr_tr896"] = fnr(res["pred_tr896"], qy, healthy_idx)
        row["fnr_cascaded_tr"] = fnr(res["pred_casc_tr"], qy, healthy_idx)
        row["fast_exit"] = res["fast_exit_pct"]
        per_episode.append(row)
        for k, v in row.items():
            if k != "ep":
                buckets.setdefault(k, []).append(v)

        ep_data = {
            "ep": ep,
            "support_bio": sb, "support_dino": sd, "support_y": sy,
            "query_idx": np.asarray(qry_idx), "query_y": qy,
            "pred1": res["pred1"], "prob1": res["prob1"], "conf1": res["conf1"],
            "pred_bio": res["pred_bio"], "prob_bio": res["prob_bio"],
            "pred_text": res["pred_text"], "prob_text": res["prob_text"],
            "pred_blend": res["pred_blend"], "prob_blend": res["prob_blend"],
            "pred_ind896": res["pred_ind896"], "prob_ind896": res["prob_ind896"],
            "pred_tr896": res["pred_tr896"], "prob_tr896": res["prob_tr896"],
            "pred_ind512": res["pred_ind512"], "prob_ind512": res["prob_ind512"],
            "pred_tr512": res["pred_tr512"], "prob_tr512": res["prob_tr512"],
            "pred_ind384": res["pred_ind384"], "prob_ind384": res["prob_ind384"],
            "pred_tr384": res["pred_tr384"], "prob_tr384": res["prob_tr384"],
            "pred_casc_ind": res["pred_casc_ind"], "pred_casc_tr": res["pred_casc_tr"],
            "fast_exit": res["fast_exit_pct"],
        }
        torch.save(ep_data, EP_DIR / f"ep{ep:02d}.pt")

        print(f"  [PV] ep{ep:02d} ind={row['fisher896_ind_acc']:.2f} "
              f"tr={row['fisher896_tr_acc']:.2f} "
              f"casc_tr={row['cascaded_tr_acc']:.2f} "
              f"fnr={row['fnr_cascaded_tr']:.2f} exit={row['fast_exit']:.1f}", flush=True)

        summary = {"protocol": {"episodes": N_EPISODES, "n_views": N_VIEWS,
                                "seed": SEED, "scale": SCALE, "w_lda": W_LDA,
                                "tau": TAU, "support_weight": 3,
                                "max_anchors": 20, "conf_threshold": 0.70},
                   "per_episode": per_episode,
                   "summary": {k: summarize(v) for k, v in buckets.items()}}
        SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary = {"protocol": {"episodes": N_EPISODES, "n_views": N_VIEWS,
                            "seed": SEED, "scale": SCALE, "w_lda": W_LDA,
                            "tau": TAU, "support_weight": 3,
                            "max_anchors": 20, "conf_threshold": 0.70},
               "per_episode": sorted(per_episode, key=lambda r: r["ep"]),
               "summary": {k: summarize(v) for k, v in buckets.items()}}
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + json.dumps(summary["summary"], indent=2))
    print(f"\n[OK] {OUT_DIR}")


if __name__ == "__main__":
    main()
