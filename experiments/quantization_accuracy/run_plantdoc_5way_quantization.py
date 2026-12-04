# -*- coding: utf-8 -*-
"""PlantDoc 5-way 5-shot FP32-vs-INT8 quantization audit (paper-aligned splits).

Reproduces the paper's PlantDoc split exactly by reading
experiments/paper_rerun/plantdoc_split_manifest.csv (the 2,668 train / 252 test
working redistribution), then evaluates the deployed ONNX FP32 and INT8
backbones on identical episodes.

Protocol (identical to experiments/paper_rerun/run_plantdoc_5way_11way.py):
  n_way=5, k_shot=5, n_views=8, n_episodes=50, seed=42
  fixed support pool, support_weight=1, max_anchors=2, conf_threshold=None
  scale=20.0, w_lda=0.75, w_text=0.20

Outputs: experiments/quantization_accuracy/results/quantization_plantdoc_5way.json

Run from the repository root:
    .\\.venv\\Scripts\\python.exe -u experiments\\quantization_accuracy\\run_plantdoc_5way_quantization.py
"""

import csv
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE), str(ROOT / "pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_quantization_accuracy as R  # noqa: E402
from pipeline.core_math import (  # noqa: E402
    calculate_shannon_confidence,
    compute_class_prototypes,
    compute_fisher_ensemble_probs,
    fit_fisher_lda,
    refine_transductive,
)
from pipeline.taxonomic_prompts import PLANTDOC_TAXONOMIC_PROMPTS as PROMPTS  # noqa: E402
import open_clip  # noqa: E402

# ---------------------------------------------------------------- configuration
DATE = "2026-12-03"
SEED = 42
K_SHOT = 5
N_VIEWS = 8
N_WAY = 5
N_EPISODES = 50
SCALE = 20.0
W_LDA = 0.75
W_TEXT = 0.20
SUPPORT_WEIGHT = 1
MAX_ANCHORS = 2
TAU = 0.35

# Folder containing train/ and test/ for the working PlantDoc redistribution.
PD_ROOT = ROOT / "plantdoc"
MANIFEST = ROOT / "experiments" / "paper_rerun" / "plantdoc_split_manifest.csv"
OUT_DIR = HERE / "results"


# ---------------------------------------------------------------------- loading
def load_from_manifest(manifest, pd_root, k_shot, seed):
    """Rebuild the exact working split described by the manifest CSV.

    Mirrors pipeline.data_engine.load_plantdoc: one shared RNG advances across
    classes in sorted order; the first k_shot shuffled train images per class
    form the support, all test images form the query.

    The manifest covers the full 2,922-image redistribution, which includes the
    training-only 'Tomato two-spotted spider mites' class (2 images) that the
    paper drops. Only classes present in BOTH splits are kept, giving the
    documented 27-class, 2,668 train / 252 test benchmark.
    """
    with open(manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_split = {"train": {}, "test": {}}
    for r in rows:
        by_split[r["split"]].setdefault(r["class"], []).append(
            pd_root / r["relative_path"].replace("\\", "/")
        )

    classes = sorted(set(by_split["train"]) & set(by_split["test"]))

    rng = random.Random(seed)
    support, query = [], []
    for idx, name in enumerate(classes):
        train_imgs = sorted(by_split["train"][name])
        shuffled = train_imgs.copy()
        rng.shuffle(shuffled)
        support.extend([(str(p), idx) for p in shuffled[:k_shot]])
        query.extend([(str(p), idx) for p in sorted(by_split["test"][name])])

    return support, query, classes


# -------------------------------------------------------------------- features
def extract_features(sessions, sup, qry, dino_tf, bioclip_tf, dino_aug, bio_aug):
    """Per-image support features (n, N_VIEWS, D) and query features (q, D)."""
    t1, t2 = sessions

    s_dino, s_bio, s_y = [], [], []
    for i, (p, y) in enumerate(sup):
        if i % 15 == 0:
            print(f"  [views] {i}/{len(sup)} support images", flush=True)
        img = Image.open(p).convert("RGB")
        d_views = [np.asarray(dino_tf(img), dtype=np.float32)]
        b_views = [np.asarray(bioclip_tf(img), dtype=np.float32)]
        torch.manual_seed(SEED + 10_000 + i)
        for _ in range(N_VIEWS - 1):
            d_views.append(np.asarray(dino_aug(img), dtype=np.float32))
            b_views.append(np.asarray(bio_aug(img), dtype=np.float32))
        s_dino.append(np.stack(d_views))
        s_bio.append(np.stack(b_views))
        s_y.append(y)

    s_dino, s_bio, s_y = np.stack(s_dino), np.stack(s_bio), np.array(s_y)

    q_dino = np.stack([np.asarray(dino_tf(Image.open(p).convert("RGB")), dtype=np.float32) for p, _ in qry])
    q_bio = np.stack([np.asarray(bioclip_tf(Image.open(p).convert("RGB")), dtype=np.float32) for p, _ in qry])
    q_y = np.array([y for _, y in qry])

    def encode(dino_x, bio_x):
        shape = dino_x.shape[:2] if dino_x.ndim == 5 else dino_x.shape[:1]
        dn = dino_x.reshape(-1, *dino_x.shape[-3:])
        bn = bio_x.reshape(-1, *bio_x.shape[-3:])
        dino_out, bio_out = [], []
        for i in range(0, len(dn), 64):
            if i % 256 == 0:
                print(f"  [onnx] {i}/{len(dn)} views", flush=True)
            _, _, f = R.run_onnx_tier1(t1, dn[i:i + 64])
            _, fb = R.run_onnx_companion(t2, bn[i:i + 64], f)
            dino_out.append(f)
            bio_out.append(fb)
        d = np.concatenate(dino_out)
        b = np.concatenate(bio_out)
        return d.reshape(*shape, -1), b.reshape(*shape, -1)

    sd, sb = encode(s_dino, s_bio)
    qd, qb = encode(q_dino, q_bio)
    return sd, sb, s_y, qd, qb, q_y


# ------------------------------------------------------------------ evaluation
def run_5way(sd, sb, s_y, qd, qb, q_y, text_protos, n_classes):
    """50-episode 5-way 5-shot with a fixed support pool (w_sup=1)."""
    tr_idx_by_c = [np.where(s_y == c)[0].tolist() for c in range(n_classes)]

    rng_pool = random.Random(SEED)
    si_fixed = []
    for c in range(n_classes):
        sh = tr_idx_by_c[c].copy()
        rng_pool.shuffle(sh)
        si_fixed.extend(sh[:K_SHOT])
    si_fixed = np.array(si_fixed)

    rng_fixed = random.Random(SEED)
    rows = []
    for _ in range(N_EPISODES):
        sampled = rng_fixed.sample(range(n_classes), N_WAY)
        cmap = {orig: loc for loc, orig in enumerate(sampled)}

        qi = np.concatenate([np.where(q_y == o)[0] for o in sampled])
        qy = np.array([cmap[v] for v in q_y[qi]], dtype=np.int64)

        idx = si_fixed[np.isin(s_y[si_fixed], sampled)]
        labels = np.array([cmap[int(v)] for v in s_y[idx]], dtype=np.int64)

        # (n_sup, N_VIEWS, D) -> (n_sup * N_VIEWS, D), label repeated per view
        sb_flat = torch.tensor(sb[idx].reshape(-1, sb.shape[-1]), dtype=torch.float32)
        sd_flat = torch.tensor(sd[idx].reshape(-1, sd.shape[-1]), dtype=torch.float32)
        sy = torch.repeat_interleave(torch.tensor(labels, dtype=torch.long), N_VIEWS)

        q_bio_t = torch.tensor(qb[qi], dtype=torch.float32)
        q_dino_t = torch.tensor(qd[qi], dtype=torch.float32)
        sub_text = text_protos[sampled]

        dino_proto = compute_class_prototypes(sd_flat, sy, N_WAY)
        bio_vis = compute_class_prototypes(sb_flat, sy, N_WAY)
        bio_proto = F.normalize((1.0 - W_TEXT) * bio_vis + W_TEXT * sub_text, dim=-1)

        pred_t1 = (SCALE * (q_dino_t @ dino_proto.t())).argmax(-1).numpy()
        pred_bio = (SCALE * (q_bio_t @ bio_proto.t())).argmax(-1).numpy()

        sj = torch.cat([sb_flat, sd_flat], dim=-1).numpy()
        qj = torch.cat([q_bio_t, q_dino_t], dim=-1)
        W, b, _ = fit_fisher_lda(sj, sy.numpy(), device="cpu")
        ind_prob, _, text_prob = compute_fisher_ensemble_probs(
            fisher_weights=W, fisher_biases=b, joint_features=qj,
            bioclip_features=q_bio_t, text_prototypes=sub_text,
            scale=SCALE, w_lda=W_LDA, device="cpu")
        pred_ind = ind_prob.argmax(dim=-1).numpy()
        pred_tr, tr_prob, _ = refine_transductive(
            support_features=sj, support_labels=sy.numpy(), query_features=qj,
            initial_preds=pred_ind, confidences=ind_prob.max(dim=-1).values,
            text_prob=text_prob, n_classes=N_WAY, support_weight=SUPPORT_WEIGHT,
            max_anchors=MAX_ANCHORS, conf_threshold=None, device="cpu", w_lda=W_LDA)

        def line(pred):
            return {"acc": float(accuracy_score(qy, pred) * 100),
                    "f1": float(f1_score(qy, pred, average="macro", zero_division=0) * 100)}

        # Cascaded edge: fast-exit where the Shannon gate accepts Tier-1.
        t1_prob = F.softmax(SCALE * (q_dino_t @ dino_proto.t()), dim=-1)
        fast_mask = (calculate_shannon_confidence(t1_prob, N_WAY) >= TAU).numpy()
        casc_prob = tr_prob.clone()
        casc_prob[fast_mask] = t1_prob[fast_mask]
        fast_exit_pct = float(100.0 * fast_mask.mean())

        rows.append({"tier1": line(pred_t1), "bioclip_only": line(pred_bio),
                     "fisher": line(pred_ind), "transductive": line(pred_tr),
                     "cascaded": line(casc_prob.argmax(-1).numpy()),
                     "fast_exit_pct": fast_exit_pct})

    out = {}
    for stage in ("tier1", "bioclip_only", "fisher", "transductive", "cascaded"):
        accs = np.array([r[stage]["acc"] for r in rows], dtype=np.float64)
        f1s = np.array([r[stage]["f1"] for r in rows], dtype=np.float64)
        out[stage] = {
            "accuracy": float(accs.mean()), "accuracy_std": float(accs.std(ddof=0)),
            "macro_f1": float(f1s.mean()), "macro_f1_std": float(f1s.std(ddof=0)),
        }
    fe = np.array([r["fast_exit_pct"] for r in rows], dtype=np.float64)
    out["fast_exit_pct"] = {"mean": float(fe.mean()), "std": float(fe.std(ddof=0))}
    return out


def main():
    t0 = time.time()

    if not MANIFEST.exists():
        raise SystemExit(f"Missing split manifest: {MANIFEST}")

    sup, qry, classes = load_from_manifest(MANIFEST, PD_ROOT, K_SHOT, SEED)
    n_classes = len(classes)

    missing_prompts = [c for c in classes if c not in PROMPTS]
    if missing_prompts:
        raise SystemExit(f"No taxonomic prompt entry for: {missing_prompts}")

    missing_files = [p for p, _ in sup + qry if not Path(p).exists()]
    if missing_files:
        raise SystemExit(
            f"{len(missing_files)} manifest images not found under {PD_ROOT} "
            f"(first: {missing_files[0]}). Point PD_ROOT at the folder "
            f"containing train/ and test/."
        )

    print(f"[PD-5WAY] classes={n_classes} support={len(sup)} query={len(qry)}", flush=True)
    if len(qry) != 252:
        print(f"[WARN] expected 252 test queries, got {len(qry)}", flush=True)

    dino_tf, bioclip_tf, dino_cfg = R.build_transforms()
    dino_aug = R.aug_pipeline(dino_cfg["mean"], dino_cfg["std"])
    bio_aug = R.aug_pipeline(*R.norm_stats(bioclip_tf))

    bioclip_model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    text_protos = []
    with torch.no_grad():
        for c in classes:
            tok = tokenizer(PROMPTS[c])
            f = F.normalize(bioclip_model.encode_text(tok), dim=-1)
            text_protos.append(F.normalize(f.mean(dim=0), dim=-1))
    text_protos = torch.stack(text_protos)

    payload = {
        "date": DATE,
        "dataset": "PlantDoc 5-way 5-shot (working 2,668/252 split via manifest)",
        "protocol": {
            "n_way": N_WAY, "k_shot": K_SHOT, "n_episodes": N_EPISODES,
            "n_views": N_VIEWS, "seed": SEED, "scale": SCALE, "w_lda": W_LDA,
            "w_text": W_TEXT, "support_weight": SUPPORT_WEIGHT,
            "max_anchors": MAX_ANCHORS, "conf_threshold": None,
            "providers": "CPUExecutionProvider",
            "n_classes": n_classes, "n_query": len(qry),
        },
        "plantdoc_5way": {},
    }

    for precision in ("fp32", "int8"):
        sessions = R.build_sessions(precision)
        sd, sb, s_y, qd, qb, q_y = extract_features(
            sessions, sup, qry, dino_tf, bioclip_tf, dino_aug, bio_aug)
        res = run_5way(sd, sb, s_y, qd, qb, q_y, text_protos, n_classes)
        payload["plantdoc_5way"][precision] = res
        print(f"[PD-5WAY] {precision}: tier1={res['tier1']['accuracy']:.2f} "
              f"bioclip={res['bioclip_only']['accuracy']:.2f} "
              f"fisher={res['fisher']['accuracy']:.2f} "
              f"transductive={res['transductive']['accuracy']:.2f}", flush=True)

    fp, i8 = payload["plantdoc_5way"]["fp32"], payload["plantdoc_5way"]["int8"]
    payload["delta_int8_minus_fp32_pp"] = {
        s: i8[s]["accuracy"] - fp[s]["accuracy"]
        for s in ("tier1", "bioclip_only", "fisher", "transductive", "cascaded")
    }

    # Tier-weighted stream latency from the measured per-stage constants.
    t1_ms, t2_ms = 59.78, 164.52
    for prec, res in (("fp32", fp), ("int8", i8)):
        fe = res["fast_exit_pct"]["mean"] / 100.0
        res["stream_latency_ms"] = fe * t1_ms + (1.0 - fe) * t2_ms
        res["stream_fps"] = 1000.0 / res["stream_latency_ms"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "quantization_plantdoc_5way.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] {out_path} ({time.time() - t0:.0f}s)", flush=True)
    print(json.dumps(payload["delta_int8_minus_fp32_pp"], indent=2), flush=True)


if __name__ == "__main__":
    main()
