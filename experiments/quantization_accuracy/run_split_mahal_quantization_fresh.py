# -*- coding: utf-8 -*-
"""FP32 vs INT8 quantization audit for the split-backbone BioDINO-Edge cascade
using the FRESH-SUPPORT 5-way PlantDoc protocol (support resampled per episode).

Protocol matches Table 6/7 of the manuscript:
  classes: 50 episodes, random.Random(42) for class sampling,
  support: random.Random(42) tri-stream, 5 fresh leaves/class per episode,
  eval: w_sup=1, max_anchors=2, conf_threshold=None (field protocol).

Output: experiments/quantization_accuracy/results/plantdoc_fresh_support_quantization_audit.json
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RERUN = ROOT / "experiments" / "paper_rerun"
for _p in (str(ROOT), str(HERE), str(RERUN), str(ROOT / "pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_quantization_accuracy as R  # noqa: E402
import run_plantdoc_5way_quantization as Q5  # noqa: E402
from run_split_mahal_quantization import (  # noqa: E402
    CACHE_DIR,
    CONFIGS,
    build_text_protos,
    summarize_delta,
)
from run_cascade_b070_matched import PD_HEALTHY_NAMES, eval_episode, species_of  # noqa: E402
from run_plantdoc_5way_50ep_comparison import summarize_episodes  # noqa: E402
from pipeline.taxonomic_prompts import PLANTDOC_TAXONOMIC_PROMPTS as PD_PROMPTS  # noqa: E402

OUT_DIR = HERE / "results"
PD_CACHE = ROOT / "cache_artifacts" / "pd_official_8view_embeddings.pt"
SEED = Q5.SEED
K_SHOT = Q5.K_SHOT
N_VIEWS = Q5.N_VIEWS
N_WAY = Q5.N_WAY
N_EPISODES = Q5.N_EPISODES


def build_episodes():
    """Reproduce the manuscript fresh-support episodes exactly."""
    cache = torch.load(PD_CACHE, map_location="cpu", weights_only=False)
    classes = list(cache["classes"])
    tr_paths = [str(p) for p in cache["train_paths"]]
    tr_y = cache["train_labels"].numpy().astype(int)
    te_paths_all = [str(p) for p in cache["test_paths"]]
    te_y = cache["test_labels"].numpy().astype(int)
    C = len(classes)

    tr_idx_c = [np.where(tr_y == c)[0].tolist() for c in range(C)]
    te_idx_c = [np.where(te_y == c)[0].tolist() for c in range(C)]

    rng_fix = random.Random(SEED)
    rng_fr = random.Random(SEED)
    union, path2idx = [], {}
    episodes = []
    for _ in range(N_EPISODES):
        samp = rng_fix.sample(range(C), N_WAY)
        sup_idx, sup_lab = [], []
        for o in samp:
            sh = tr_idx_c[o].copy()
            rng_fr.shuffle(sh)
            for i in sh[:K_SHOT]:
                p = tr_paths[i]
                if p not in path2idx:
                    path2idx[p] = len(union)
                    union.append((p, int(tr_y[i])))
                sup_idx.append(path2idx[p])
                sup_lab.append(int(tr_y[i]))
        episodes.append({"samp": samp, "sup_idx": sup_idx, "sup_lab": sup_lab})

    return {
        "classes": classes, "C": C, "tr_y": tr_y, "te_y": te_y,
        "te_paths": te_paths_all, "te_idx_c": te_idx_c,
        "union": union, "episodes": episodes,
    }


def extract_or_load(tag, precision, sup, qry, dino_tf, bioclip_tf, dino_aug, bio_aug, no_cache=False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = CACHE_DIR / f"{tag}_{precision}.npz"
    if cp.exists() and not no_cache:
        d = np.load(cp)
        print(f"  [cache] {cp.name}", flush=True)
        return d["sd"], d["sb"], d["s_y"], d["qd"], d["qb"], d["q_y"]
    sessions = R.build_sessions(precision)
    t0 = time.time()
    sd, sb, s_y, qd, qb, q_y = Q5.extract_features(sessions, sup, qry, dino_tf, bioclip_tf, dino_aug, bio_aug)
    dt = round(time.time() - t0, 1)
    np.savez_compressed(cp, sd=sd, sb=sb, s_y=s_y, qd=qd, qb=qb, q_y=q_y, seconds=np.array([dt]))
    print(f"  [onnx] {cp.name} in {dt}s", flush=True)
    return sd, sb, s_y, qd, qb, q_y


def main():
    t_start = time.time()
    ap_args = sys.argv[1:]
    no_cache = "--no-cache" in ap_args

    ep = build_episodes()
    classes, C = ep["classes"], ep["C"]
    union, episodes = ep["union"], ep["episodes"]
    te_paths, te_y, te_idx_c = ep["te_paths"], ep["te_y"], ep["te_idx_c"]

    print(f"[info] classes={C} episodes={len(episodes)} distinct support={len(union)} queries={len(te_paths)}", flush=True)

    dino_tf, bioclip_tf, dino_cfg = R.build_transforms()
    dino_aug = R.aug_pipeline(dino_cfg["mean"], dino_cfg["std"])
    bio_aug = R.aug_pipeline(*R.norm_stats(bioclip_tf))

    text_protos = build_text_protos(classes, PD_PROMPTS)
    h_27 = [i for i, c in enumerate(classes) if c in PD_HEALTHY_NAMES]
    sp_27 = np.array([species_of(c) for c in classes])

    sup_list = [(p, int(y)) for p, y in union]
    qry_list = [(p, int(y)) for p, y in zip(te_paths, te_y)]

    out = {"pd_official_5way_fresh": {}}
    for prec in ("fp32", "int8"):
        print(f"\n[PD fresh] precision={prec}", flush=True)
        sd, sb, s_y, qd, qb, q_y = extract_or_load(
            "pd_official_freshpool", prec, sup_list, qry_list, dino_tf, bioclip_tf, dino_aug, bio_aug, no_cache
        )
        qb_t = torch.tensor(qb, dtype=torch.float32)
        qd_t = torch.tensor(qd, dtype=torch.float32)
        recs = []
        for e in episodes:
            samp = e["samp"]
            cmap = {o: l for l, o in enumerate(samp)}
            sub_c = [classes[o] for o in samp]
            sub_h = [i for i, c in enumerate(sub_c) if c in PD_HEALTHY_NAMES]
            sub_sp = np.array([species_of(c) for c in sub_c])
            qi = np.concatenate([te_idx_c[o] for o in samp])
            qy = np.array([cmap[v] for v in q_y[qi]], dtype=np.int64)
            idx = np.array(e["sup_idx"], dtype=int)
            labels = np.array([cmap[v] for v in e["sup_lab"]], dtype=np.int64)
            sb_ep = torch.tensor(sb[idx].reshape(-1, 512), dtype=torch.float32)
            sd_ep = torch.tensor(sd[idx].reshape(-1, 384), dtype=torch.float32)
            sy_ep = torch.repeat_interleave(torch.tensor(labels, dtype=torch.long), N_VIEWS)
            res = eval_episode(
                sb_ep, sd_ep, sy_ep, qb_t[qi], qd_t[qi], qy,
                text_protos[samp], N_WAY, sub_h, sub_sp, 1, 2, None,
            )
            recs.append({k: res[k] for k in CONFIGS})
        out["pd_official_5way_fresh"][prec] = summarize_episodes(recs)

    out["pd_official_5way_fresh"]["delta_int8_minus_fp32_pp"] = summarize_delta(
        out["pd_official_5way_fresh"]["fp32"], out["pd_official_5way_fresh"]["int8"]
    )

    out_path = OUT_DIR / "plantdoc_fresh_support_quantization_audit.json"
    payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    payload.update(out)
    payload["date"] = "2026-12-10"
    payload["dataset"] = "plantdoc-official"
    payload["protocol"] = "5-way 5-shot FRESH support (resampled per episode)"
    payload["method"] = "Mahal_cal T1 + Split-Fisher T2 + beta_h=0.70 + tau=0.90 + nohf"
    payload["runtime_s"] = round(time.time() - t_start, 1)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s = out["pd_official_5way_fresh"]
    print("\n=== Fresh-support 5-way PlantDoc: FP32 vs INT8 ===")
    for cfg in CONFIGS:
        f = s["fp32"]["summary"][cfg]["acc"]["mean"]
        i = s["int8"]["summary"][cfg]["acc"]["mean"]
        d = s["delta_int8_minus_fp32_pp"][cfg]["delta_acc_pp"]
        print(f"  {cfg:<24} FP32 {f:6.2f}%  INT8 {i:6.2f}%  dAcc {d:+.2f}pp")
    print(f"\n[OK] saved {out_path}")


if __name__ == "__main__":
    main()
