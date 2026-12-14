# -*- coding: utf-8 -*-
"""Build cache_artifacts/pd_official_8view_embeddings.pt from the Official PlantDoc release."""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(ROOT / "pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.biodino_edge_pipeline import build_text_prototypes, load_backbones  # noqa: E402
from pipeline.data_engine import (  # noqa: E402
    _list_images,
    build_augmentation_pipeline,
    compute_clean_test_mask,
    extract_norm_stats,
    resolve_plantdoc_paths,
)
from pipeline.taxonomic_prompts import PLANTDOC_TAXONOMIC_PROMPTS  # noqa: E402

PD_OFFICIAL_ROOT = ROOT / "plantdoc_extracted" / "PlantDoc-Dataset-master"
OUT_CACHE = ROOT / "cache_artifacts" / "pd_official_8view_embeddings.pt"
SEED = 42
N_VIEWS = 8


def main():
    if OUT_CACHE.exists():
        print(f"[cache] {OUT_CACHE} already exists.", flush=True)
        return

    t0 = time.time()
    train_dir, test_dir = resolve_plantdoc_paths(PD_OFFICIAL_ROOT)
    if not train_dir or not test_dir:
        raise FileNotFoundError(f"Official PlantDoc train/test not found under {PD_OFFICIAL_ROOT}")

    tr_map = {d.name.replace(" ", "_"): d for d in train_dir.iterdir() if d.is_dir()}
    te_map = {d.name.replace(" ", "_"): d for d in test_dir.iterdir() if d.is_dir()}
    classes = sorted(set(tr_map) & set(te_map))
    assert all(c in PLANTDOC_TAXONOMIC_PROMPTS for c in classes), "Prompt key mismatch"

    train_paths, train_labels = [], []
    test_paths, test_labels = [], []
    for idx, cls_name in enumerate(classes):
        for p in _list_images(tr_map[cls_name]):
            train_paths.append(str(p))
            train_labels.append(idx)
        for p in _list_images(te_map[cls_name]):
            test_paths.append(str(p))
            test_labels.append(idx)

    print(
        f"[official PD] classes={len(classes)} | train={len(train_paths)} | test={len(test_paths)}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_backbones(device)
    aug_bio = build_augmentation_pipeline(*extract_norm_stats(models.bioclip_transforms))
    aug_dino = build_augmentation_pipeline(models.dino_config["mean"], models.dino_config["std"])

    text_protos = build_text_prototypes(
        classes, PLANTDOC_TAXONOMIC_PROMPTS, models.bioclip_model, models.tokenizer, device
    ).cpu()
    text_protos = F.normalize(text_protos.float(), dim=-1)

    tr_bio_list, tr_dino_list = [], []
    with torch.no_grad():
        for i, p in enumerate(train_paths):
            img = Image.open(p).convert("RGB")
            torch.manual_seed(SEED + 10_000 + i)
            bv = torch.stack([models.bioclip_transforms(img)] + [aug_bio(img) for _ in range(N_VIEWS - 1)]).to(device)
            dv = torch.stack([models.dino_transforms(img)] + [aug_dino(img) for _ in range(N_VIEWS - 1)]).to(device)
            tr_bio_list.append(F.normalize(models.bioclip_model.encode_image(bv).float(), dim=-1).cpu())
            tr_dino_list.append(F.normalize(models.dino_model(dv).float(), dim=-1).cpu())
            if (i + 1) % 300 == 0 or (i + 1) == len(train_paths):
                print(f"  [train 8-view] {i + 1}/{len(train_paths)} ({time.time() - t0:.1f}s)", flush=True)

        te_bio_list, te_dino_list = [], []
        for i in range(0, len(test_paths), 64):
            imgs = [Image.open(p).convert("RGB") for p in test_paths[i : i + 64]]
            bv = torch.stack([models.bioclip_transforms(im) for im in imgs]).to(device)
            dv = torch.stack([models.dino_transforms(im) for im in imgs]).to(device)
            te_bio_list.append(F.normalize(models.bioclip_model.encode_image(bv).float(), dim=-1).cpu())
            te_dino_list.append(F.normalize(models.dino_model(dv).float(), dim=-1).cpu())

    clean_mask, dup_paths = compute_clean_test_mask(train_paths, test_paths)
    print(f"  [MD5 audit] clean test={sum(clean_mask)}/{len(test_paths)} | duplicates={len(dup_paths)}", flush=True)

    payload = {
        "source": str(PD_OFFICIAL_ROOT),
        "classes": classes,
        "train_paths": train_paths,
        "train_labels": torch.tensor(train_labels, dtype=torch.long),
        "train_bio_8view": torch.stack(tr_bio_list, dim=0),
        "train_dino_8view": torch.stack(tr_dino_list, dim=0),
        "test_paths": test_paths,
        "test_labels": torch.tensor(test_labels, dtype=torch.long),
        "test_bio": torch.cat(te_bio_list, dim=0),
        "test_dino": torch.cat(te_dino_list, dim=0),
        "text_protos": text_protos,
        "clean_test_mask": torch.tensor(clean_mask, dtype=torch.bool),
        "dup_test_paths": dup_paths,
    }
    OUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, OUT_CACHE)
    print(f"[OK] Saved {OUT_CACHE} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
