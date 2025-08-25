#!/usr/bin/env python
import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
from tqdm import tqdm


def parse_args():
    ap = argparse.ArgumentParser(description="Prepare DIOR-mini COCO dataset and register Detectron2 datasets.")
    ap.add_argument("--root", type=str, default=os.environ.get("DATA_ROOT", "datasets/dior"),
                    help="Root dir containing JPEGImages/ and Annotations/")
    ap.add_argument("--classes", type=str, nargs="+",
                    default=["airplane", "ship", "vehicle", "storage-tank"],
                    help="Selected classes")
    ap.add_argument("--max-train", type=int, default=150, help="Max train images")
    ap.add_argument("--max-val", type=int, default=50, help="Max val images")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out", type=str, default="datasets/dior_coco", help="Output COCO dir")
    return ap.parse_args()


def find_paths(root: Path) -> Tuple[Path, Path]:
    images = root / "JPEGImages"
    ann = root / "Annotations"
    if not images.exists() or not ann.exists():
        raise FileNotFoundError(f"Missing DIOR under {root}. Expected 'JPEGImages' and 'Annotations'.")
    return images, ann


def parse_voc_ann(fp: Path) -> Tuple[int, int, List[Tuple[str, List[int]]]]:
    tree = ET.parse(str(fp))
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    objs = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        bnd = obj.find("bndbox")
        xmin = int(float(bnd.find("xmin").text))
        ymin = int(float(bnd.find("ymin").text))
        xmax = int(float(bnd.find("xmax").text))
        ymax = int(float(bnd.find("ymax").text))
        bw = max(0, xmax - xmin)
        bh = max(0, ymax - ymin)
        if bw <= 0 or bh <= 0:
            continue
        objs.append((name, [xmin, ymin, bw, bh]))
    return w, h, objs


def collect_items(images_dir: Path, ann_dir: Path, keep_classes: set) -> List[Tuple[Path, Path, int, int, List[Tuple[str, List[int]]]]]:
    items = []
    for img_fp in images_dir.glob("*.jpg"):
        ann_fp = ann_dir / (img_fp.stem + ".xml")
        if not ann_fp.exists():
            continue
        try:
            w, h, objs = parse_voc_ann(ann_fp)
        except Exception:
            continue
        if any(o[0] in keep_classes for o in objs):
            items.append((img_fp, ann_fp, w, h, objs))
    return items


def build_coco(items, classes: List[str], split: str, out_root: Path) -> Dict:
    name_to_id = {n: i + 1 for i, n in enumerate(classes)}
    images = []
    annotations = []
    categories = [{"id": cid, "name": n} for n, cid in name_to_id.items()]
    img_out_dir = out_root / "images" / split
    img_out_dir.mkdir(parents=True, exist_ok=True)
    ann_id = 1
    for img_id, (img_fp, _ann_fp, w, h, objs) in enumerate(items, start=1):
        dst = img_out_dir / img_fp.name
        if not dst.exists():
            shutil.copy2(img_fp, dst)
        images.append({"file_name": str(dst.resolve()), "id": img_id, "width": w, "height": h})
        for name, bbox in objs:
            if name not in name_to_id:
                continue
            x, y, bw, bh = bbox
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": name_to_id[name],
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "area": int(bw) * int(bh),
                "iscrowd": 0,
            })
            ann_id += 1
    return {"images": images, "annotations": annotations, "categories": categories}


def maybe_register(out_root: Path, classes: List[str]):
    try:
        from detectron2.data.datasets import register_coco_instances
        from detectron2.data import MetadataCatalog
        train_json = str((out_root / "instances_train.json").resolve())
        val_json = str((out_root / "instances_val.json").resolve())
        img_root = str((out_root / "images").resolve())
        register_coco_instances("dior_train_mini", {}, train_json, img_root)
        register_coco_instances("dior_val_mini", {}, val_json, img_root)
        MetadataCatalog.get("dior_train_mini").thing_classes = classes
        MetadataCatalog.get("dior_val_mini").thing_classes = classes
        print("[INFO] Registered datasets: dior_train_mini, dior_val_mini")
    except Exception as e:
        print(f"[WARN] Skipped dataset registration: {e}")


def main():
    args = parse_args()
    random.seed(args.seed)
    root = Path(args.root)
    out_root = Path(args.out)
    keep = set(args.classes)

    images_dir, ann_dir = find_paths(root)
    items = collect_items(images_dir, ann_dir, keep)
    random.Random(args.seed).shuffle(items)
    train_items = items[: args.max_train]
    val_items = items[args.max_train : args.max_train + args.max_val]
    print(f"[INFO] Train images selected: {len(train_items)} | Val: {len(val_items)}")

    coco_train = build_coco(train_items, args.classes, "train", out_root)
    coco_val = build_coco(val_items, args.classes, "val", out_root)

    (out_root).mkdir(parents=True, exist_ok=True)
    with open(out_root / "instances_train.json", "w") as f:
        json.dump(coco_train, f)
    with open(out_root / "instances_val.json", "w") as f:
        json.dump(coco_val, f)
    print(f"[INFO] Wrote COCO to {out_root}")

    maybe_register(out_root, args.classes)


if __name__ == "__main__":
    main()

