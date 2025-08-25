#!/usr/bin/env python
import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
from tqdm import tqdm


VISDRONE_CLASS_MAP = {
    1: "pedestrian",
    2: "people",  # not used by default
    3: "bicycle",
    4: "car",
    5: "van",  # not used by default
    6: "truck",  # not used by default
    7: "tricycle",  # not used by default
    8: "awning-tricycle",  # not used by default
    9: "bus",
    10: "motor",
    11: "others",
}


def parse_args():
    ap = argparse.ArgumentParser(description="Prepare VisDrone-mini COCO dataset and register Detectron2 datasets.")
    ap.add_argument("--root", type=str, default=os.environ.get("DATA_ROOT", "datasets/visdrone"),
                    help="Root dir containing VisDrone2019-DET-train and VisDrone2019-DET-val")
    ap.add_argument("--classes", type=str, nargs="+",
                    default=["car", "pedestrian", "bicycle", "bus"],
                    help="Selected classes")
    ap.add_argument("--max-train", type=int, default=150, help="Max train images")
    ap.add_argument("--max-val", type=int, default=50, help="Max val images")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out", type=str, default="datasets/visdrone_coco", help="Output COCO dir")
    return ap.parse_args()


def find_split_paths(root: Path, split: str) -> Tuple[Path, Path]:
    d = root / f"VisDrone2019-DET-{split}"
    images = d / "images"
    ann = d / "annotations"
    if not images.exists() or not ann.exists():
        raise FileNotFoundError(f"Missing VisDrone {split} under {d}. Expected subfolders 'images' and 'annotations'.")
    return images, ann


def read_ann_file(fp: Path) -> List[Tuple[int, int, int, int, int]]:
    """Return list of (x,y,w,h,cat_id) for valid objects.
    VisDrone DET format: x, y, w, h, score, category, truncation, occlusion
    We ignore regions with category==0 or 11 (others) and invalid sizes.
    """
    out = []
    with fp.open("r") as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 6:
                continue
            try:
                x, y, w, h = map(int, parts[:4])
                cat = int(parts[5])
            except Exception:
                continue
            if w <= 0 or h <= 0:
                continue
            if cat <= 0:
                continue
            out.append((x, y, w, h, cat))
    return out


def collect_images(images_dir: Path, ann_dir: Path, keep_class_ids: set) -> List[Tuple[Path, Path, List[Tuple[int,int,int,int,int]]]]:
    items = []
    for ann_fp in ann_dir.glob("*.txt"):
        img_name = ann_fp.stem + ".jpg"
        img_fp = images_dir / img_name
        if not img_fp.exists():
            # Some images may be .png
            img_fp = images_dir / (ann_fp.stem + ".png")
            if not img_fp.exists():
                continue
        objs = read_ann_file(ann_fp)
        # Keep only if contains at least one selected class
        if any(o[4] in keep_class_ids for o in objs):
            items.append((img_fp, ann_fp, objs))
    return items


def build_coco(items: List[Tuple[Path, Path, List[Tuple[int,int,int,int,int]]]],
               classes: List[str],
               split: str,
               out_root: Path) -> Dict:
    name_to_id = {n: i + 1 for i, n in enumerate(classes)}  # COCO category ids start at 1
    id_map = {cid: VISDRONE_CLASS_MAP[cid] for cid in set(o[4] for _, _, objs in items for o in objs) if cid in VISDRONE_CLASS_MAP}
    # map from original class id -> our contiguous id if in selected classes
    orig_to_new = {orig: name_to_id[name] for orig, name in id_map.items() if name in name_to_id}

    images = []
    annotations = []
    categories = [{"id": cid, "name": n} for n, cid in name_to_id.items()]

    img_out_dir = out_root / "images" / split
    img_out_dir.mkdir(parents=True, exist_ok=True)

    ann_id = 1
    for img_id, (img_fp, _ann_fp, objs) in enumerate(items, start=1):
        try:
            with Image.open(img_fp) as im:
                w, h = im.size
        except Exception:
            # fallback to copy and skip size
            try:
                shutil.copy2(img_fp, img_out_dir / img_fp.name)
            except Exception:
                pass
            continue
        # copy image into target dir (small subset -> OK)
        dst = img_out_dir / img_fp.name
        if not dst.exists():
            shutil.copy2(img_fp, dst)

        images.append({
            "file_name": str(dst.resolve()),
            "id": img_id,
            "width": w,
            "height": h,
        })

        for x, y, bw, bh, cat in objs:
            if cat not in orig_to_new:
                continue
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": orig_to_new[cat],
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "area": int(bw) * int(bh),
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    return coco


def save_coco(coco: Dict, out_json: Path):
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w") as f:
        json.dump(coco, f)


def sample_items(items: List[Tuple[Path, Path, List[Tuple[int,int,int,int,int]]]], max_images: int, seed: int,
                 keep_class_ids: set) -> List[Tuple[Path, Path, List[Tuple[int,int,int,int,int]]]]:
    # Keep only images with at least one selected class and deduplicate
    filtered = []
    for img_fp, ann_fp, objs in items:
        if any(o[4] in keep_class_ids for o in objs):
            filtered.append((img_fp, ann_fp, objs))
    random.Random(seed).shuffle(filtered)
    return filtered[:max_images]


def maybe_register_datasets(out_root: Path, classes: List[str]):
    try:
        from detectron2.data.datasets import register_coco_instances
        from detectron2.data import MetadataCatalog
        train_json = str((out_root / "instances_train.json").resolve())
        val_json = str((out_root / "instances_val.json").resolve())
        train_name = "visdrone_train_mini"
        val_name = "visdrone_val_mini"
        img_root = str((out_root / "images").resolve())
        register_coco_instances(train_name, {}, train_json, img_root)
        register_coco_instances(val_name, {}, val_json, img_root)
        MetadataCatalog.get(train_name).thing_classes = classes
        MetadataCatalog.get(val_name).thing_classes = classes
        print(f"[INFO] Registered datasets: {train_name}, {val_name}")
    except Exception as e:
        print(f"[WARN] Skipped dataset registration: {e}")


def main():
    args = parse_args()
    random.seed(args.seed)
    root = Path(args.root)
    out_root = Path(args.out)

    # map selected classes to original ids by name
    name_to_orig = {v: k for k, v in VISDRONE_CLASS_MAP.items()}
    missing = [c for c in args.classes if c not in name_to_orig]
    if missing:
        raise ValueError(f"Unknown class names for VisDrone: {missing}. Available: {sorted(name_to_orig.keys())}")
    keep_ids = {name_to_orig[c] for c in args.classes}

    # Train
    train_images, train_anns = find_split_paths(root, "train")
    train_items = collect_images(train_images, train_anns, keep_ids)
    train_items = sample_items(train_items, args.max_train, args.seed, keep_ids)
    print(f"[INFO] Train images selected: {len(train_items)}")

    # Val
    val_images, val_anns = find_split_paths(root, "val")
    val_items = collect_images(val_images, val_anns, keep_ids)
    val_items = sample_items(val_items, args.max_val, args.seed + 1, keep_ids)
    print(f"[INFO] Val images selected: {len(val_items)}")

    # Build COCO
    coco_train = build_coco(train_items, args.classes, "train", out_root)
    coco_val = build_coco(val_items, args.classes, "val", out_root)

    save_coco(coco_train, out_root / "instances_train.json")
    save_coco(coco_val, out_root / "instances_val.json")
    print(f"[INFO] Wrote COCO to {out_root}")

    # Try to register
    maybe_register_datasets(out_root, args.classes)


if __name__ == "__main__":
    main()

