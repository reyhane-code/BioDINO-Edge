# -*- coding: utf-8 -*-
"""Method-consistent 8-view cascade audit on PlantVillage.

Complements ``run_augmented_eval.py`` by routing the Tier-1 uncertainty gate to
the transductive Tier-2 decisions (rather than the inductive ones). Each episode
draws five support leaves per class, expands them to eight augmented views, and
scores the cached single-view query embeddings. Outputs the paired inductive,
transductive, monolithic-cascade, and cascade-transductive accuracies together
with the cascade FNR and fast-exit coverage.

Usage:
  .venv\\Scripts\\python.exe experiments\\paper_rerun\\run_augmented_cascade.py
"""

import json
import random
import sys
import time
from pathlib import Path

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
OUT = Path(__file__).resolve().parent / "results" / "augmented_cascade_2026-12-02.json"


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
        return torch.cat(bio_out).numpy(), torch.cat(dino_out).numpy()


def score(sup_bio, sup_dino, sup_y, q_bio, q_dino, n_classes, text_protos,
          support_weight=3, max_anchors=20, conf_threshold=0.70,
          scale=20.0, w_lda=0.75, tau=0.35):
    s_joint = np.concatenate([sup_bio, sup_dino], axis=-1)
    W, b, _ = fit_fisher_lda(s_joint, sup_y, device="cpu")

    q_bio_t, q_dino_t = torch.tensor(q_bio), torch.tensor(q_dino)
    dino_protos = compute_class_prototypes(torch.tensor(sup_dino), torch.tensor(sup_y), n_classes)
    bio_vis = compute_class_prototypes(torch.tensor(sup_bio), torch.tensor(sup_y), n_classes)
    bio_protos = F.normalize(0.80 * bio_vis + 0.20 * text_protos, dim=-1)
    prob1 = F.softmax(scale * (q_dino_t @ dino_protos.t()), dim=-1)
    conf1 = calculate_shannon_confidence(prob1, n_classes)
    pred1 = prob1.argmax(-1).numpy()

    joint = torch.cat([q_bio_t, q_dino_t], dim=-1)
    ens, _, text_p = compute_fisher_ensemble_probs(
        fisher_weights=W, fisher_biases=b, joint_features=joint,
        bioclip_features=q_bio_t, text_prototypes=text_protos,
        scale=scale, w_lda=w_lda, device="cpu")
    pred_ind = ens.argmax(-1).numpy()

    pred_tr, _, _ = refine_transductive(
        support_features=s_joint, support_labels=sup_y, query_features=joint,
        initial_preds=pred_ind, confidences=ens.max(-1).values, text_prob=text_p,
        n_classes=n_classes, support_weight=support_weight, max_anchors=max_anchors,
        conf_threshold=conf_threshold, device="cpu", w_lda=w_lda)

    deep = (conf1 < tau).numpy()
    pred_casc_ind = pred1.copy()
    pred_casc_ind[deep] = pred_ind[deep]
    pred_casc_tr = pred1.copy()
    pred_casc_tr[deep] = pred_tr[deep]
    return {"pred1": pred1, "pred_ind": pred_ind, "pred_tr": pred_tr,
            "pred_casc_ind": pred_casc_ind, "pred_casc_tr": pred_casc_tr,
            "fast_exit_pct": float((~deep).mean() * 100)}


def m(pred, y):
    return {"acc": float(accuracy_score(y, pred) * 100),
            "f1": float(f1_score(y, pred, average="macro", zero_division=0) * 100)}


def fnr(pred, y, healthy_idx):
    dis = ~np.isin(y, list(healthy_idx))
    if not dis.any():
        return 0.0
    return float((np.isin(pred[dis], list(healthy_idx))).mean() * 100)


def summarize(a):
    a = np.asarray(a, float)
    s = a.std(ddof=1) if len(a) > 1 else 0.0
    return {"mean": float(a.mean()), "std": float(s),
            "ci95": [float(a.mean() - 1.96 * s / np.sqrt(len(a))),
                     float(a.mean() + 1.96 * s / np.sqrt(len(a)))],
            "peak": float(a.max()), "min": float(a.min()), "n": int(len(a))}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_backbones(device)
    ex = Extractor(models, device)

    cache = torch.load(CACHE, map_location="cpu")
    classes = cache["novel_classes"]
    n_classes = len(classes)
    text_protos = cache["bio_text_protos"]
    all_bio = cache["bio_feats"].numpy()
    all_dino = cache["dino_feats"].numpy()
    all_y = cache["labels"].numpy()
    paths = cache["paths"]
    healthy_idx = [i for i, c in enumerate(classes) if "healthy" in c.lower()]
    print(f"[PV] {len(paths)} images, {n_classes} classes", flush=True)

    buckets = {k: [] for k in ("tier1", "inductive", "transductive", "cascaded_ind",
                               "cascaded_tr", "f1_cascaded_tr", "fnr_cascaded_tr",
                               "fnr_tr", "fast_exit")}
    per_episode = []

    for ep in range(N_EPISODES):
        rng = random.Random(SEED + ep * 17)
        sup_idx, qry_idx = [], []
        for c in range(n_classes):
            c_idx = np.where(all_y == c)[0].tolist()
            rng.shuffle(c_idx)
            sup_idx.extend(c_idx[:5])
            qry_idx.extend(c_idx[5:])
        sup_paths = [paths[i] for i in sup_idx]
        sb, sd = ex.views_batched(sup_paths, f"PV-ep{ep}-support")
        sy = np.repeat(all_y[sup_idx], N_VIEWS)
        res = score(sb, sd, sy, all_bio[qry_idx], all_dino[qry_idx], n_classes, text_protos)
        qy = all_y[qry_idx]
        row = {"ep": ep,
               "tier1": m(res["pred1"], qy)["acc"],
               "inductive": m(res["pred_ind"], qy)["acc"],
               "transductive": m(res["pred_tr"], qy)["acc"],
               "cascaded_ind": m(res["pred_casc_ind"], qy)["acc"],
               "cascaded_tr": m(res["pred_casc_tr"], qy)["acc"],
               "f1_cascaded_tr": m(res["pred_casc_tr"], qy)["f1"],
               "fnr_cascaded_tr": fnr(res["pred_casc_tr"], qy, healthy_idx),
               "fnr_tr": fnr(res["pred_tr"], qy, healthy_idx),
               "fast_exit": res["fast_exit_pct"]}
        per_episode.append(row)
        for k in buckets:
            buckets[k].append(row[k])
        print(f"  [PV] ep{ep:02d} ind={row['inductive']:.2f} tr={row['transductive']:.2f} "
              f"casc_ind={row['cascaded_ind']:.2f} casc_tr={row['cascaded_tr']:.2f} "
              f"fnr={row['fnr_cascaded_tr']:.2f} exit={row['fast_exit']:.1f}", flush=True)

    out = {"protocol": {"episodes": N_EPISODES, "n_views": N_VIEWS, "seed": SEED,
                        "tau": 0.35, "support_weight": 3, "max_anchors": 20,
                        "conf_threshold": 0.70},
           "summary": {k: summarize(v) for k, v in buckets.items()},
           "per_episode": per_episode}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n" + json.dumps(out["summary"], indent=2))
    print(f"\n[OK] {OUT}")


if __name__ == "__main__":
    main()
