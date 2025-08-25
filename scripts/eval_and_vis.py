#!/usr/bin/env python
import argparse
import csv
import json
import os
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from defrcn.config import get_cfg
from defrcn.engine import DefaultPredictor
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from defrcn.evaluation import COCOEvaluator
from defrcn.dataloader import build_detection_test_loader
from detectron2.utils.visualizer import Visualizer, ColorMode


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate checkpoints and generate visualizations + report")
    ap.add_argument("--exp-root", type=str, default="outputs", help="Outputs root containing base/ and kshot_K*/")
    ap.add_argument("--report", type=str, default="reports/technical_report.md", help="Report path")
    ap.add_argument("--config", type=str, default="configs/defrcn_visdrone_fewshot.yaml", help="Config file for evaluation")
    ap.add_argument("--dataset", type=str, default="visdrone_coco", help="Dataset root name (for paths)")
    ap.add_argument("--val-name", type=str, default="visdrone_val_mini", help="Registered validation dataset name")
    ap.add_argument("--classes", type=str, nargs="+", default=["car", "pedestrian", "bicycle", "bus"], help="Class names (ordered)")
    ap.add_argument("--num-vis", type=int, default=16, help="Number of visualization images")
    return ap.parse_args()


def ensure_val_registered(dataset_root: Path, val_name: str, classes: List[str]):
    try:
        _ = DatasetCatalog.get(val_name)
        return
    except Exception:
        pass
    val_json = dataset_root / "instances_val.json"
    img_root = dataset_root / "images"
    if not val_json.exists():
        raise FileNotFoundError(f"Val JSON missing: {val_json}")
    register_coco_instances(val_name, {}, str(val_json.resolve()), str(img_root.resolve()))
    MetadataCatalog.get(val_name).thing_classes = classes


def build_cfg(config_path: Path, num_classes: int, score_thresh: float = 0.3):
    cfg = get_cfg()
    cfg.merge_from_file(str(config_path))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    cfg.MODEL.DEVICE = "cuda"
    return cfg


def eval_checkpoint(cfg, dataset_name: str, weights_path: Path) -> dict:
    cfg = cfg.clone()
    cfg.MODEL.WEIGHTS = str(weights_path.resolve())
    predictor = DefaultPredictor(cfg)
    evaluator = COCOEvaluator(dataset_name, output_dir=str(weights_path.parent / "inference"))
    val_loader = build_detection_test_loader(cfg, dataset_name)
    results = inference_on_dataset(predictor.model, val_loader, evaluator)
    return results


def visualize(cfg, dataset_name: str, weights_path: Path, out_dir: Path, num_vis: int):
    from detectron2.data import DatasetCatalog
    dataset = DatasetCatalog.get(dataset_name)
    cfg = cfg.clone()
    cfg.MODEL.WEIGHTS = str(weights_path.resolve())
    predictor = DefaultPredictor(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    # sample evenly across the dataset
    step = max(1, len(dataset) // num_vis)
    idxs = list(range(0, len(dataset), step))[:num_vis]
    saved = []
    for i in idxs:
        entry = dataset[i]
        img = np.asarray(Image.open(entry["file_name"]).convert("RGB"))
        outputs = predictor(img)
        v = Visualizer(img[:, :, ::-1], MetadataCatalog.get(dataset_name), instance_mode=ColorMode.IMAGE)
        v = v.draw_instance_predictions(outputs["instances"].to("cpu"))
        out_fp = out_dir / f"vis_{i:05d}.jpg"
        Image.fromarray(v.get_image()[:, :, ::-1]).save(out_fp)
        saved.append(out_fp)
    return saved


def write_metrics_csv(csv_path: Path, rows: List[List[str]]):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "AP", "AP50"])  # COCO metrics (AP, AP50)
        for r in rows:
            writer.writerow(r)


def write_report(md_path: Path, classes: List[str], metrics_rows: List[List[str]], vis_images: List[Path]):
    md_path.parent.mkdir(parents=True, exist_ok=True)
    with md_path.open("w") as f:
        f.write("# FSOD Aerial Demo — Technical Report\n\n")
        f.write("## Dataset\n")
        f.write("- Source: VisDrone-mini (preferred) or DIOR-mini\n")
        f.write(f"- Classes: {', '.join(classes)}\n\n")
        f.write("## Protocol\n")
        f.write("- Base pretrain on mini train split; few-shot fine-tune on novel classes with K in {1,5,10} (seed=42).\n")
        f.write("- Base classes: {car,bus}; Novel classes: {bicycle,pedestrian} (default).\n\n")
        f.write("## Config\n")
        f.write("- Model: Faster R-CNN R-50-FPN (DeFRCN).\n")
        f.write("- Short schedules to fit single-GPU runtime.\n\n")
        f.write("## Metrics (COCO AP / AP50 on val)\n\n")
        for r in metrics_rows:
            f.write(f"- {r[0]}: AP={r[1]}, AP50={r[2]}\n")
        f.write("\n## Visualizations\n")
        for p in vis_images[:48]:
            rel = os.path.relpath(p, md_path.parent)
            f.write(f"![]({rel})\n")


def main():
    args = parse_args()
    exp_root = Path(args.exp_root)
    dataset_root = Path("datasets") / args.dataset
    ensure_val_registered(dataset_root, args.val_name, args.classes)
    cfg = build_cfg(Path(args.config), num_classes=len(args.classes), score_thresh=0.3)

    # evaluate base and K-shot runs
    rows = []
    vis_images = []

    # base
    base_ckpt = exp_root / "base" / "model_final.pth"
    if base_ckpt.exists():
        res = eval_checkpoint(cfg, args.val_name, base_ckpt)
        ap = res.get("bbox", {}).get("AP", "-")
        ap50 = res.get("bbox", {}).get("AP50", "-")
        rows.append(["base", f"{ap:.3f}" if isinstance(ap, float) else str(ap), f"{ap50:.3f}" if isinstance(ap50, float) else str(ap50)])
        vis_images += visualize(cfg, args.val_name, base_ckpt, exp_root / "vis" / "base", args.num_vis)
    else:
        rows.append(["base", "-", "-"])

    # few-shot
    for K in [1, 5, 10]:
        ckpt = exp_root / f"kshot_K{K}" / "model_final.pth"
        if ckpt.exists():
            res = eval_checkpoint(cfg, args.val_name, ckpt)
            ap = res.get("bbox", {}).get("AP", "-")
            ap50 = res.get("bbox", {}).get("AP50", "-")
            rows.append([f"kshot_K{K}", f"{ap:.3f}" if isinstance(ap, float) else str(ap), f"{ap50:.3f}" if isinstance(ap50, float) else str(ap50)])
            vis_images += visualize(cfg, args.val_name, ckpt, exp_root / "vis" / f"kshot_K{K}", args.num_vis)
        else:
            rows.append([f"kshot_K{K}", "-", "-"])

    write_metrics_csv(exp_root / "metrics.csv", rows)
    write_report(Path(args.report), args.classes, rows, vis_images)
    print(f"[INFO] Wrote metrics to {exp_root / 'metrics.csv'} and report to {args.report}")


if __name__ == "__main__":
    main()
