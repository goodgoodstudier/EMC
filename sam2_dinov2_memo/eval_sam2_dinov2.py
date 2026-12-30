# -*- coding: utf-8 -*-
"""Evaluation entry point for EMC on OWOD benchmarks.

The evaluator loads a manifest covering the M-OWODB task split and computes
ORE metrics with the known/previous/unknown class partition of the requested
task. The manifest GT boxes use the 80-class global index space.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import torchvision.transforms as transforms

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ROOT, os.path.join(_ROOT, "segment-anything-2"), os.path.dirname(_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config.config import Config, config
from evaluate_ore import OREMetrics
from sam2_dinov2_memo.sam2_isl_model import SAM2ISLModel
from utils.logger import setup_logger

logger = logging.getLogger("MEMO")

_DEFAULT_MANIFEST = os.path.join(
    _ROOT, "datasets_coco_voc", "OWOD_ImageSets", "t1_test_manifest", "manifest.json")


class _ManifestDS(torch.utils.data.Dataset):
    """官方 manifest -> (img[3,H,W] 0-1, target[G,5], path)。GT 缩放到 IMAGE_SIZE。"""

    def __init__(self, manifest_path, img_size, limit=0):
        with open(manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.img_size = img_size
        images = [im for im in self.manifest["images"]
                  if im.get("file_name") and os.path.exists(im["file_name"])]
        if limit and limit < len(images):
            images = images[:limit]
        self.images = images
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        logger.info(f"[EvalData] manifest={manifest_path} n_images={len(self.images)} "
                    f"img_size={img_size}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        im = self.images[idx]
        from PIL import Image
        pil = Image.open(im["file_name"]).convert("RGB")
        w0, h0 = pil.size or (0, 0)
        t = self.tf(pil)
        sx, sy = self.img_size / w0 if w0 else 1.0, self.img_size / h0 if h0 else 1.0
        boxes = []
        for b in im.get("gt", []):
            x1, y1, x2, y2, lbl = b
            if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
                boxes.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy, lbl])
        target = torch.tensor(boxes, dtype=torch.float32) if boxes \
            else torch.zeros((0, 5), dtype=torch.float32)
        return t, target, im["file_name"]


def _collate(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    paths = [b[2] for b in batch]
    return images, targets, paths


def _bbox_iou(a, b):
    """两个 [x1,y1,x2,y2] 框的 IoU。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + bb - inter
    return inter / union if union > 1e-9 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--benchmark", choices=["m-owodb", "s-owodb"], default="m-owodb")
    ap.add_argument("--task", type=int, default=1)
    ap.add_argument("--manifest", type=str, default="")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--score-thresh", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--json-out", type=str, default="",
                    help="评测完成后把 metrics dict 写入该 JSON 路径")
    ap.add_argument("--dump-instance-json", type=str, default="",
                    help="同时把每个未知实例的(预测伪标签, GT未知类)导出到该 JSON, "
                         "供 Purity/NMI/ARI 细分指标使用")
    ap.add_argument("--config-override", type=str, action="append", default=[],
                    help="运行前 setattr(config, KEY, VALUE) 覆盖配置, 可重复传")
    args = ap.parse_args()

    setup_logger("MEMO", rank=0)
    Config.set_benchmark(args.benchmark)
    if args.img_size:
        config.IMAGE_SIZE = args.img_size
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config.DEVICE = str(device)
    for ov in args.config_override:
        if "=" not in ov:
            continue
        key, val = ov.split("=", 1)
        val = val.strip()
        cur = getattr(config, key, None)
        if isinstance(cur, bool):
            val = val.lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            val = int(val)
        elif isinstance(cur, float):
            val = float(val)
        setattr(config, key.strip(), val)
        logger.info(f"[ConfigOverride] {key} = {val}")
    logger.info(f"[Eval] benchmark={args.benchmark} task={args.task} "
                f"img_size={config.IMAGE_SIZE} dev={device} ckpt={args.ckpt}")

    model = SAM2ISLModel(config).to(device)
    model.load_checkpoint(args.ckpt)
    model._get_sam2()
    model.train(False)

    k_labels, _ = model.prototype_lib.get_known_prototypes()
    known_labels = list(k_labels) if k_labels else list(Config.get_task_categories(args.task))
    prev_classes = set(Config.get_task_categories(args.task - 1)) if args.task > 1 else set()
    unknown_classes = set()
    for t in range(args.task + 1, 5):
        unknown_classes |= set(Config.get_task_new_categories(t))
    logger.info(f"[Eval] known={len(known_labels)} prev={len(prev_classes)} "
                f"unknown={len(unknown_classes)}")

    metrics = OREMetrics(known_classes=set(known_labels),
                         unknown_classes=unknown_classes,
                         previous_classes=prev_classes,
                         iou_threshold=0.5)

    manifest = args.manifest or _DEFAULT_MANIFEST
    if not os.path.exists(manifest):
        raise FileNotFoundError(f"manifest 不存在: {manifest}\n"
                                f"请通过 --manifest 指定评测 manifest 文件")
    ds = _ManifestDS(manifest, config.IMAGE_SIZE, limit=args.limit)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                         collate_fn=_collate, num_workers=0)

    u2code = {}
    instance_meta = []
    with torch.no_grad():
        for idx, (images, targets, paths) in enumerate(loader):
            img_np = (images[0].clamp(0, 1) * 255).permute(1, 2, 0) \
                .to(torch.uint8).cpu().numpy()
            results = model.inference(np.ascontiguousarray(img_np), key=paths[0])
            t_labels = targets[0] if (targets is not None and len(targets) > 0) else None

            n = len(results)
            boxes = np.array([r["bbox"] for r in results], dtype=np.float32).reshape(-1, 4) \
                if n else np.zeros((0, 4), dtype=np.float32)
            scores = np.array([r["score"] for r in results], dtype=np.float32) \
                if n else np.zeros((0,), dtype=np.float32)
            labs_int, is_known = [], []
            for r in results:
                if r.get("kind") in ("unknown", "new_unknown"):
                    s = r["label"]
                    if s not in u2code:
                        u2code[s] = -1000 - len(u2code)
                    labs_int.append(u2code[s])
                    is_known.append(False)
                else:
                    labs_int.append(int(r["label"]))
                    is_known.append(r["label"] in metrics.known_classes)
            labels = np.array(labs_int, dtype=np.float32)
            is_known = np.array(is_known, dtype=bool)
            low = scores < args.score_thresh
            labels[low] = -1
            is_known[low] = False
            metrics.add_prediction(boxes, scores, labels, is_known, image_id=idx)

            if t_labels is not None and t_labels.numel():
                gt_boxes = t_labels[:, :4].numpy()
                gt_lbl = t_labels[:, 4].long().numpy().astype(np.int32)
            else:
                gt_boxes = np.zeros((0, 4), dtype=np.float32)
                gt_lbl = np.zeros((0,), dtype=np.int32)
            metrics.add_ground_truth(gt_boxes, gt_lbl, image_id=idx)

            if args.dump_instance_json:
                u_gt_mask = np.isin(gt_lbl, list(unknown_classes))
                u_gt_boxes = gt_boxes[u_gt_mask]
                u_gt_lbl = gt_lbl[u_gt_mask]
                for r in results:
                    if r.get("kind") not in ("unknown", "new_unknown"):
                        continue
                    bx = r["bbox"]
                    best_gt, best_iou = -1, 0.0
                    for gi, gb in enumerate(u_gt_boxes):
                        iou = _bbox_iou(bx, gb)
                        if iou >= 0.5 and iou > best_iou:
                            best_iou, best_gt = iou, int(u_gt_lbl[gi])
                    instance_meta.append({"pred_label": str(r["label"]),
                                          "gt_unknown_label": best_gt,
                                          "iou": float(best_iou)})

            if idx % 100 == 0:
                logger.info(f"[Eval] img {idx}/{len(ds)} det={n}")

    result = metrics.compute_metrics()
    metrics.print_metrics()
    if args.json_out:
        import json as _json
        with open(args.json_out, "w", encoding="utf-8") as f:
            _json.dump({k: float(v) for k, v in result.items()},
                       f, indent=2, ensure_ascii=False)
        logger.info(f"[Eval] json metrics -> {args.json_out}")
    if args.dump_instance_json:
        import json as _json
        with open(args.dump_instance_json, "w", encoding="utf-8") as f:
            _json.dump(instance_meta, f, indent=2, ensure_ascii=False)
        logger.info(f"[Eval] instance meta -> {args.dump_instance_json} "
                    f"n={len(instance_meta)}")
    logger.info(f"[Eval] done. known_class={len(known_labels)} "
                f"unknown_proto={len(getattr(model.prototype_lib, 'unknown_protos', {}))} "
                f"n_unk_clusters={len(u2code)}")


if __name__ == "__main__":
    main()
