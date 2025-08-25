#!/usr/bin/env python
import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set


def parse_args():
    ap = argparse.ArgumentParser(description="Create K-shot splits from COCO train JSON and register datasets.")
    ap.add_argument("--dataset", type=str, required=True,
                    help="Base dataset name: visdrone_coco or dior_coco (used for output naming)")
    ap.add_argument("--root", type=str, default=None,
                    help="Root dir for COCO: defaults to datasets/<dataset>")
    ap.add_argument("--novel", type=str, nargs="+", default=["bicycle", "pedestrian"], help="Novel classes")
    ap.add_argument("--base", type=str, nargs="+", default=["car", "bus"], help="Base classes")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10], help="K values")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    return ap.parse_args()


def load_coco(train_json: Path) -> Dict:
    with train_json.open("r") as f:
        return json.load(f)


def index_coco(coco: Dict):
    imgs = {im["id"]: im for im in coco["images"]}
    cats_by_id = {c["id"]: c for c in coco["categories"]}
    catid_by_name = {c["name"]: c["id"] for c in coco["categories"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    return imgs, cats_by_id, catid_by_name, anns_by_img


def choose_novel_images(anns_by_img, catid_by_name, novel_names: List[str], K: int, seed: int) -> Dict[str, List[int]]:
    rng = random.Random(seed)
    chosen = {}
    used: Set[int] = set()
    for name in novel_names:
        cid = catid_by_name[name]
        candidates = [img_id for img_id, alist in anns_by_img.items() if any(a["category_id"] == cid for a in alist)]
        rng.shuffle(candidates)
        # prefer disjoint images across novel classes
        pick = []
        for img_id in candidates:
            if img_id in used:
                continue
            pick.append(img_id)
            used.add(img_id)
            if len(pick) >= K:
                break
        # if not enough, allow reuse
        if len(pick) < K:
            for img_id in candidates:
                if img_id not in pick:
                    pick.append(img_id)
                if len(pick) >= K:
                    break
        chosen[name] = pick[:K]
    return chosen


def build_kshot_coco(coco, imgs, anns_by_img, base_ids: Set[int], novel_selection: Dict[str, List[int]], catid_by_name) -> Dict:
    keep_images: Set[int] = set()
    # include all images that contain base classes
    for img_id, alist in anns_by_img.items():
        if any(a["category_id"] in base_ids for a in alist):
            keep_images.add(img_id)
    # include selected novel class images
    for ids in novel_selection.values():
        keep_images.update(ids)

    images = [imgs[i] for i in sorted(keep_images) if i in imgs]

    # keep annotations for kept images
    annotations = []
    for img_id in keep_images:
        for a in anns_by_img.get(img_id, []):
            annotations.append(a)

    # keep categories unchanged
    categories = coco["categories"]

    # reindex annotation ids to be sequential
    for i, a in enumerate(annotations, start=1):
        a["id"] = i

    return {"images": images, "annotations": annotations, "categories": categories}


def register_dataset_if_possible(out_json: Path, img_root: Path, name: str, classes: List[str]):
    try:
        from detectron2.data.datasets import register_coco_instances
        from detectron2.data import MetadataCatalog
        register_coco_instances(name, {}, str(out_json.resolve()), str(img_root.resolve()))
        MetadataCatalog.get(name).thing_classes = classes
        print(f"[INFO] Registered dataset: {name}")
    except Exception as e:
        print(f"[WARN] Could not register dataset {name}: {e}")


def main():
    args = parse_args()
    random.seed(args.seed)
    ds_root = Path(args.root) if args.root else Path("datasets") / args.dataset
    train_json = ds_root / "instances_train.json"
    if not train_json.exists():
        raise FileNotFoundError(f"Train JSON not found: {train_json}")
    coco = load_coco(train_json)
    imgs, cats_by_id, catid_by_name, anns_by_img = index_coco(coco)

    # validate class names exist
    for n in args.base + args.novel:
        if n not in catid_by_name:
            raise ValueError(f"Class '{n}' not found in dataset categories: {list(catid_by_name.keys())}")
    base_ids = {catid_by_name[n] for n in args.base}

    out_root = Path("datasets") / f"{args.dataset.split('_')[0]}_kshot"
    out_root.mkdir(parents=True, exist_ok=True)
    img_root = ds_root / "images" / "train"

    selections_log = {}
    for K in args.shots:
        sel = choose_novel_images(anns_by_img, catid_by_name, args.novel, K, args.seed)
        selections_log[f"K{K}"] = sel
        k_dir = out_root / f"K{K}"
        k_dir.mkdir(parents=True, exist_ok=True)
        k_coco = build_kshot_coco(coco, imgs, anns_by_img, base_ids, sel, catid_by_name)
        out_json = k_dir / "instances_train.json"
        with out_json.open("w") as f:
            json.dump(k_coco, f)
        # register
        ds_name = f"visdrone_train_mini_kshot_K{K}" if "visdrone" in args.dataset else f"dior_train_mini_kshot_K{K}"
        register_dataset_if_possible(out_json, img_root, ds_name, [c["name"] for c in coco["categories"]])
        print(f"[INFO] Wrote {out_json}")

    # Log selections
    with (out_root / "kshot_selections.json").open("w") as f:
        json.dump(selections_log, f, indent=2)
    print(f"[INFO] Saved selection log to {out_root / 'kshot_selections.json'}")


if __name__ == "__main__":
    main()

