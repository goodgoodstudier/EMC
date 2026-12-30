# -*- coding: utf-8 -*-
"""Training entry point for EMC on OWOD task sequences.

Each task uses the official imageset and keeps ground-truth annotations for
the task's known classes; prototype libraries persist across tasks through
checkpoints.

Usage
-----
PYTHONPATH=$PWD python sam2_dinov2_memo/train_sam2_dinov2.py \
    --benchmark m-owodb --task 1,2,3,4 --save-dir checkpoints/sam2_dinov2
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import xml.etree.ElementTree as ET
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.transforms as transforms
from collections import Counter, defaultdict
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ROOT, os.path.join(_ROOT, "segment-anything-2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config.config import Config, config
from sam2_dinov2_memo.sam2_isl_model import SAM2ISLModel
from utils.logger import setup_logger

logger = logging.getLogger("MEMO")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _apply_config_overrides(cfg, overrides):
    """把 --config-override KEY=VALUE 依次 setattr 到 config 对象。

    列表型字段（如 PROJ_HIDDEN_DIMS）原先无法通过命令行覆盖：值会以字符串形式
    写回，随后在构建投影层时被逐字符迭代。这里支持方括号字面量，例如
    --config-override "PROJ_HIDDEN_DIMS=[2048,1024]"。
    """
    import ast

    for ov in overrides:
        if "=" not in ov:
            continue
        key, val = ov.split("=", 1)
        key, val = key.strip(), val.strip()
        cur = getattr(cfg, key, None)
        if isinstance(cur, bool):
            val = val.lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            val = int(val)
        elif isinstance(cur, float):
            val = float(val)
        elif isinstance(cur, (list, tuple)) or (val.startswith("[") and val.endswith("]")):
            val = ast.literal_eval(val)
        setattr(cfg, key, val)
        logger.info(f"[ConfigOverride] {key} = {val}")


def is_voc_stem(stem: str) -> bool:
    """VOC id 含下划线(VOC2012) 或 <=7 位纯数字(VOC2007)；否则 COCO。"""
    s = stem.strip()
    if "_" in s:
        return True
    if s.isdigit():
        return len(s) <= 7
    return False


class _OWODTrainDS(Dataset):
    """给定 stems，加载图片(0-1 float 张量, 不做 ImageNet Normalize)与已知类 GT。"""

    def __init__(self, stems, task_id, benchmark, img_size,
                 voc_img=None, voc_ann=None, coco_img=None, coco_ann=None):
        self.task_id = task_id
        self.img_size = img_size
        self.name_to_global = Config.get_name_to_global()
        self.coco_id_to_global = Config.get_coco_id_to_global()
        self.valid = set(Config.get_task_categories(task_id))
        self.voc_img = voc_img or config.VOC_TRAIN_IMAGE_DIR
        self.voc_ann = voc_ann or config.VOC_TRAIN_ANNO_DIR
        self.coco_img = coco_img or config.COCO_TRAIN_IMAGE_DIR
        self.coco_ann = coco_ann or config.COCO_TRAIN_ANNO_DIR
        self.items = []
        for s in stems:
            s = s.strip()
            if not s:
                continue
            if is_voc_stem(s):
                ip = os.path.join(self.voc_img, s + ".jpg")
                ap = os.path.join(self.voc_ann, s + ".xml")
            else:
                ip = os.path.join(self.coco_img, s + ".jpg")
                ap = os.path.join(self.coco_ann, s + ".txt")
            if os.path.exists(ip):
                self.items.append((s, ip, ap))
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        self._cache: dict = {}
        logger.info(f"[OWOD-Data] task={task_id} stems={len(stems)} "
                    f"valid={len(self.items)} img_size={img_size}")

    def __len__(self):
        return len(self.items)

    def _boxes(self, s, ann_path):
        if s in self._cache:
            return self._cache[s]
        b = self._parse_voc(ann_path) if is_voc_stem(s) else self._parse_coco(ann_path)
        b = [x for x in b if x[4] in self.valid]
        self._cache[s] = b
        return b

    def _parse_voc(self, ap):
        out = []
        if os.path.exists(ap):
            try:
                for o in ET.parse(ap).getroot().findall("object"):
                    g = self.name_to_global.get(o.find("name").text.strip())
                    if g is None:
                        continue
                    b = o.find("bndbox")
                    x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
                    x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
                    if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
                        out.append([x1, y1, x2, y2, g])
            except Exception:
                return out
        return out

    def _parse_coco(self, ap):
        out = []
        if os.path.exists(ap):
            try:
                for line in open(ap, encoding="utf-8"):
                    p = line.split()
                    if len(p) < 5:
                        continue
                    g = self.coco_id_to_global.get(int(float(p[0])))
                    if g is None:
                        continue
                    x1, y1, x2, y2 = (float(p[1]), float(p[2]), float(p[3]), float(p[4]))
                    if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
                        out.append([x1, y1, x2, y2, g])
            except Exception:
                return out
        return out

    def __getitem__(self, idx):
        s, ip, ap = self.items[idx]
        img = Image.open(ip).convert("RGB")
        w0, h0 = img.size
        t = self.tf(img)
        sx, sy = self.img_size / w0, self.img_size / h0
        boxes = self._boxes(s, ap)
        if boxes:
            scaled = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy, b[4]] for b in boxes]
            target = torch.tensor(scaled, dtype=torch.float32)
        else:
            target = torch.zeros((0, 5), dtype=torch.float32)
        return t, target, s


def _collate(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    paths = [b[2] for b in batch]
    return images, targets, paths


class _GTBoxCropDS(Dataset):
    """t1-projector 数据：用 GT 框直接从图裁 crop（不跑 SAM2 提案）。

    每条 item = 一个已知类 GT 框的归一化 crop [3,224,224] + 全局类标签。
    crop_fn 用模型的 _resize_and_normalize，保证与推理/建库同口径。
    """

    def __init__(self, stems, task_id, benchmark, crop_fn, max_img_cache=256):
        self.crop_fn = crop_fn
        self.name_to_global = Config.get_name_to_global()
        self.coco_id_to_global = Config.get_coco_id_to_global()
        self.valid = set(int(c) for c in Config.get_task_categories(task_id))
        self.voc_img = config.VOC_TRAIN_IMAGE_DIR
        self.voc_ann = config.VOC_TRAIN_ANNO_DIR
        self.coco_img = config.COCO_TRAIN_IMAGE_DIR
        self.coco_ann = config.COCO_TRAIN_ANNO_DIR
        self._img_cache: dict = {}
        self._max_img_cache = max_img_cache
        self.crop_size = int(getattr(config, "CROP_SIZE", 224))
        self.patch_size = max(1, self.crop_size // 16)
        self.mask_thr = float(getattr(config, "MASK_WEIGHTS_THRESH", 0.5))
        self.crop_items = []
        for s in stems:
            s = s.strip()
            if not s:
                continue
            if is_voc_stem(s):
                ip = os.path.join(self.voc_img, s + ".jpg")
                ap = os.path.join(self.voc_ann, s + ".xml")
            else:
                ip = os.path.join(self.coco_img, s + ".jpg")
                ap = os.path.join(self.coco_ann, s + ".txt")
            if not os.path.exists(ip):
                continue
            boxes = self._parse(ap, ip)
            boxes = [b for b in boxes if int(b[4]) in self.valid]
            for b in boxes:
                self.crop_items.append((ip, tuple(b)))
        self.class_counts = Counter(int(b[4]) for _, b in self.crop_items)
        logger.info(f"[T1-proj-Data] task={task_id} imgs_scanned={len(stems)} "
                    f"crops={len(self.crop_items)} classes={len(self.class_counts)}")

    def _parse(self, ap, ip):
        out = []
        if not os.path.exists(ap):
            return out
        try:
            if is_voc_stem(os.path.splitext(os.path.basename(ip))[0]):
                for o in ET.parse(ap).getroot().findall("object"):
                    g = self.name_to_global.get(o.find("name").text.strip())
                    if g is None:
                        continue
                    b = o.find("bndbox")
                    x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
                    x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
                    if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
                        out.append([x1, y1, x2, y2, g])
            else:
                for line in open(ap, encoding="utf-8"):
                    p = line.split()
                    if len(p) < 5:
                        continue
                    g = self.coco_id_to_global.get(int(float(p[0])))
                    if g is None:
                        continue
                    x1, y1, x2, y2 = (float(p[1]), float(p[2]), float(p[3]), float(p[4]))
                    if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
                        out.append([x1, y1, x2, y2, g])
        except Exception as e:
            logger.warning(f"[T1-proj-Data] 解析失败 {ap}: {e}")
        return out

    def _open(self, ip):
        img = self._img_cache.get(ip)
        if img is None:
            img = Image.open(ip).convert("RGB")
            if len(self._img_cache) >= self._max_img_cache:
                self._img_cache.clear()
            self._img_cache[ip] = img
        return img

    def _patch_mask(self, H, W):
        """letterbox 后内容区（非灰边）在 16x16 patch 上的二值覆盖 mask [L]。

        与 _resize_and_normalize 同几何：等比例缩放后居中粘贴，内容区居中。
        覆盖率高于 MASK_WEIGHTS_THRESH 的 patch 记 1（物体内部），灰边记 0。
        """
        T, ps = self.crop_size, self.patch_size
        scale = min(T / H, T / W)
        new_H, new_W = max(1, int(H * scale)), max(1, int(W * scale))
        y_off, x_off = (T - new_H) // 2, (T - new_W) // 2
        hp = wp = T // ps
        w = torch.zeros(hp * wp)
        for i in range(hp):
            for j in range(wp):
                py0, py1 = i * ps, (i + 1) * ps
                px0, px1 = j * ps, (j + 1) * ps
                oy = min(py1, y_off + new_H) - max(py0, y_off)
                ox = min(px1, x_off + new_W) - max(px0, x_off)
                inter = max(0.0, oy) * max(0.0, ox)
                if inter / (ps * ps) > self.mask_thr:
                    w[i * wp + j] = 1.0
        return w

    def __len__(self):
        return len(self.crop_items)

    def __getitem__(self, idx):
        ip, (x1, y1, x2, y2, cl) = self.crop_items[idx]
        img = self._open(ip)
        W, H = img.size
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(W, int(x2)), min(H, int(y2))
        if cx2 - cx1 >= 2 and cy2 - cy1 >= 2:
            t = torch.from_numpy(
                np.asarray(img.crop((cx1, cy1, cx2, cy2)), dtype=np.float32).transpose(2, 0, 1))
        else:
            t = torch.from_numpy(np.asarray(img, dtype=np.float32).transpose(2, 0, 1))
        if t.numel() == 0 or t.shape[0] != 3:
            t = torch.zeros(3, 224, 224)
        mw = self._patch_mask(t.shape[1], t.shape[2])
        return self.crop_fn(t), mw, int(cl)


def _collate_crops(batch):
    crops = torch.stack([b[0] for b in batch], dim=0)
    masks = torch.stack([b[1] for b in batch], dim=0)
    labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return crops, masks, labels


def run_t1_projector(args, config, raw, device, rank, is_main, logger):
    """冻结 backbone，用 GT 框直裁 crop + 类平衡 CE 重训投影层，然后重建全部已知原型。

    只训练 extractor.projector 与 extractor.aux_classifier；SAM2 / 原型 / 其他头全 bypass。
    输出保存到 <save-dir>/task{task}_projector.pth（不改写源 ckpt）。
    """
    task_id = args.task
    split = os.path.join(args.imagesets, f"t{task_id}_train.txt")
    stems = [ln.strip() for ln in open(split, encoding="utf-8") if ln.strip()]
    if args.limit and args.limit < len(stems):
        stems = stems[:args.limit]
    crop_fn = getattr(raw, "_resize_and_normalize")
    ds = _GTBoxCropDS(stems, task_id, args.benchmark, crop_fn)
    loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True,
                        collate_fn=_collate_crops, num_workers=0, drop_last=False)
    n_aux = int(getattr(config, "AUX_NUM_CLASSES", 20))
    counts = ds.class_counts
    logger.info(f"[t1-projector] AUX_NUM_CLASSES={n_aux} classes_found={len(counts)}")

    for p in raw.parameters():
        p.requires_grad = False
    for p in raw.extractor.projector.parameters():
        p.requires_grad = True
    for p in raw.extractor.aux_classifier.parameters():
        p.requires_grad = True
    trainable = [p for p in raw.parameters() if p.requires_grad]
    logger.info(f"[t1-projector] trainable params = {sum(p.numel() for p in trainable):,} "
                f"(projector + aux_classifier)")

    opt = torch.optim.Adam(trainable, lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    power = float(getattr(config, "CLASS_BALANCE_POWER", 0.5))
    ema = float(getattr(config, "CLASS_BALANCE_EMA", 0.99))
    epochs = args.epochs or 20
    total_steps = 0

    for epoch in range(epochs):
        raw.train()
        epoch_loss, n = 0.0, 0
        for crops, masks, labels in loader:
            crops, masks, labels = crops.to(device), masks.to(device), labels.to(device)
            raw.extractor(crops, masks)
            logits = raw.extractor.aux_classifier(raw.extractor._last_proj_out)
            for _c in torch.unique(labels):
                _ci = int(_c)
                _cnt = float((labels == _c).sum())
                raw.class_count_ema[_ci] = ema * raw.class_count_ema[_ci] + (1 - ema) * _cnt
            _k = min(int(raw.num_known_classes), n_aux)
            cw = torch.ones(n_aux, device=logits.device)
            cw[:_k] = (1.0 / raw.class_count_ema[:_k].clamp(min=1.0)).pow(power)
            cw[:_k] = cw[:_k] / cw[:_k].mean().clamp(min=1e-6)
            loss = F.cross_entropy(logits, labels, weight=cw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, config.GRAD_CLIP_NORM)
            opt.step()
            total_steps += 1
            epoch_loss += float(loss)
            n += 1
            if n % 20 == 0:
                logger.info(f"[t1-projector] ep{epoch} step{n} loss={float(loss):.4f}")
            if args.max_steps is not None and total_steps >= args.max_steps:
                break
        if n:
            logger.info(f"[t1-projector] ep{epoch} avg_loss={epoch_loss / n:.4f}")
        if args.max_steps is not None and total_steps >= args.max_steps:
            logger.info(f"[t1-projector] reached max_steps={args.max_steps}, stop early")
            break

    pl = raw.prototype_lib
    if hasattr(pl, "known_protos"):
        pl.known_protos.clear()
    if hasattr(pl, "known_buffer"):
        pl.known_buffer.clear()
    per_class = defaultdict(list)
    min_known = int(getattr(config, "MIN_KNOWN_SAMPLES", 5))
    max_per_class = max(1, int(args.max_per_class))
    with torch.no_grad():
        for s in range(0, len(ds), config.BATCH_SIZE):
            idx = list(range(s, min(s + config.BATCH_SIZE, len(ds))))
            cb = torch.stack([ds[i][0] for i in idx]).to(device)
            mw = torch.stack([ds[i][1] for i in idx]).to(device)
            labs = [ds[i][2] for i in idx]
            feats = raw.extractor(cb, mw)
            for f, l in zip(feats, labs):
                per_class[int(l)].append(f.detach().cpu())
    seeded, skipped = [], []
    for cl in sorted(per_class):
        fl = per_class[cl][:max_per_class]
        if len(fl) < max(2, min_known):
            skipped.append(cl)
            logger.warning(f"[t1-projector] 类 {cl} 样本不足 "
                           f"({len(fl)} < {max(2, min_known)})，跳过")
            continue
        feats = torch.stack(fl)
        pl.update_known_em(feats, [cl] * len(feats), global_step=raw.global_step)
        p = pl.known_protos.get(cl)
        if p is not None:
            p.mean_sim = float(F.cosine_similarity(
                feats, feats.mean(dim=0, keepdim=True)).mean().item())
        seeded.append(cl)
    logger.info(f"[t1-projector] 原型重建: seeded {len(seeded)} 类, skipped {len(skipped)} 类")

    out = os.path.join(args.save_dir, f"task{task_id}_projector.pth")
    if is_main:
        os.makedirs(args.save_dir, exist_ok=True)
        raw.save_checkpoint(out, epochs - 1, task_id)
        logger.info(f"[t1-projector] 已保存 {out} （源 ckpt 未改动）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["m-owodb", "s-owodb"], default="m-owodb")
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--tasks", type=str, default="1,2,3,4")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--save-dir", type=str, default="checkpoints/sam2_dinov2")
    ap.add_argument("--imagesets", type=str,
                    default=os.path.join(_ROOT, "OWOD_ImageSets", "OWOD_imagesets"))
    ap.add_argument("--resume", type=str, default="", help="上一任务 ckpt 续训")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--freeze-projector", action="store_true",
                    help="冻结 DINOv2Extractor.projector，只训练头/原型，用于坐标漂移消融")
    ap.add_argument("--mode", choices=["train", "t1-projector"], default="train",
                    help="t1-projector: 冻结 backbone, GT 直裁 + 类平衡 CE 重训投影层并重建已知原型")
    ap.add_argument("--max-per-class", type=int, default=200,
                    help="t1-projector 重建已知原型时每类的样本上限")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-name", type=str, default="MEMO",
                    help="日志文件名前缀, 用于区分不同 run (logs/{log-name}_rank{rank}_*.log)")
    ap.add_argument("--config-override", type=str, action="append", default=[],
                    help="运行前 setattr(config, KEY, VALUE) 覆盖配置, 可重复传 (如 "
                         "--config-override USE_DECOUPLED_PROTO=False)")
    args = ap.parse_args()
    _apply_config_overrides(config, args.config_override)

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_dist = world_size > 1
    if is_dist:
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
        rank = dist.get_rank()
    else:
        rank = 0
    device = torch.device(f"cuda:{local_rank}" if local_rank >= 0
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    is_main = rank == 0

    global logger
    logger = setup_logger(args.log_name, rank=rank)
    Config.set_benchmark(args.benchmark)
    set_seed(args.seed + rank)
    config.DEVICE = str(device)

    if args.img_size:
        config.IMAGE_SIZE = args.img_size
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    epochs = args.epochs or config.EPOCHS_PER_TASK
    logger.info(f"[Train] benchmark={args.benchmark} img_size={config.IMAGE_SIZE} "
                f"batch={config.BATCH_SIZE} epochs={epochs} dev={device} "
                f"world={world_size} rank={rank}")

    tasks = [args.task] if args.task is not None else \
        [int(x) for x in args.tasks.split(",") if x.strip()]
    config.AUX_NUM_CLASSES = max(len(Config.get_task_categories(t)) for t in tasks)
    logger.info(f"[Train] AUX_NUM_CLASSES={config.AUX_NUM_CLASSES}")

    raw = SAM2ISLModel(config).to(device)
    if args.mode == "t1-projector":
        if not (args.resume and os.path.exists(args.resume)):
            logger.error("[t1-projector] --resume 必须指向已存在的 T1 ckpt（如 task1_final.pth）")
            sys.exit(1)
        raw.load_checkpoint(args.resume)
        logger.info(f"[t1-projector] 初始化自 {args.resume}")
        run_t1_projector(args, config, raw, device, rank, is_main, logger)
        if is_dist:
            dist.destroy_process_group()
        return
    raw._get_sam2()
    if is_dist:
        raw.ddp_rank = rank
    if getattr(args, "freeze_projector", False):
        n_frozen = 0
        for _name, _p in raw.named_parameters():
            if "projector" in _name:
                _p.requires_grad_(False)
                n_frozen += 1
        logger.info(f"[Train] projector frozen: {n_frozen} tensors")
    trainable = [p for p in raw.parameters() if p.requires_grad]
    logger.info(f"[Train] trainable params = {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.Adam([p for p in trainable], lr=config.LR,
                                 weight_decay=config.WEIGHT_DECAY)

    if args.resume and os.path.exists(args.resume):
        raw.load_checkpoint(args.resume)
        logger.info(f"[Train] resumed from {args.resume}")

    if is_dist:
        model = torch.nn.parallel.DistributedDataParallel(
            raw, device_ids=[local_rank], find_unused_parameters=True)
    else:
        model = raw

    os.makedirs(args.save_dir, exist_ok=True)
    if is_main:
        raw.unknown_save_dir = args.save_dir
        try:
            if not str(getattr(config, 'UNKNOWN_DUMP_DIR', '') or ''):
                config.UNKNOWN_DUMP_DIR = os.path.join(args.save_dir, 'sacd_dump')
        except Exception:
            pass

    total_steps = 0
    _done_stop = False

    for task_id in tasks:
        split = os.path.join(args.imagesets, f"t{task_id}_train.txt")
        stems = [ln.strip() for ln in open(split, encoding="utf-8") if ln.strip()]
        if args.limit and args.limit < len(stems):
            stems = stems[:args.limit]
        ds = _OWODTrainDS(stems, task_id, args.benchmark, config.IMAGE_SIZE)
        sampler = None
        if is_dist:
            sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank,
                                         shuffle=True, drop_last=False)
        loader = DataLoader(ds, batch_size=config.BATCH_SIZE,
                            shuffle=(sampler is None), sampler=sampler,
                            collate_fn=_collate, num_workers=0, drop_last=False)

        for epoch in range(epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()
            epoch_loss = 0.0
            n = 0
            for step, (images, targets, paths) in enumerate(loader):
                if _done_stop:
                    break
                images = images.to(device)
                gt_boxes = [t[:, :4].to(device).float() for t in targets]
                gt_labels = [t[:, 4].long().tolist() for t in targets]
                loss_dict, stats = model(images, gt_boxes, gt_labels,
                                         task_id=task_id, epoch=epoch, image_keys=paths)
                loss = loss_dict["total_loss"]
                if not torch.isfinite(loss):
                    logger.warning(f"[Train] task={task_id} ep{epoch} step{step} "
                                   f"non-finite loss {loss.item():.4f}, skip")
                    continue
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in trainable], config.GRAD_CLIP_NORM)
                optimizer.step()
                total_steps += 1
                if args.max_steps is not None and total_steps >= args.max_steps:
                    logger.info(f"[Train] reached global max_steps={args.max_steps}, "
                                f"stopping at gstep={raw.global_step}")
                    _done_stop = True
                epoch_loss += float(loss)
                n += 1
                if step % 10 == 0:
                    logger.info(
                        f"[Train] task={task_id} ep{epoch} step{step} "
                        f"loss={float(loss):.4f} gstep={raw.global_step} "
                        f"proto(k/u/b)={len(getattr(raw.prototype_lib, 'known_protos', {}))}/"
                        f"{len(getattr(raw.prototype_lib, 'unknown_protos', {}))}/"
                        f"{len(getattr(raw.prototype_lib, 'background_protos', {}))} "
                        f"ubuf={stats.get('u_buf', 0)} ucand={stats.get('u_cand', 0)} "
                        f"uk={stats.get('u_k', 0)} "
                        f"usim={stats.get('u_sim', (0, 0, 0))[0]:.2f}/"
                        f"{stats.get('u_sim', (0, 0, 0))[1]:.2f}/"
                        f"{stats.get('u_sim', (0, 0, 0))[2]:.2f} "
                        f"upre={stats.get('u_pre_keep', 0)}/{stats.get('u_pre_n', 0)} "
                        f"kdir={stats.get('n_known_direct', 0)} "
                        f"nkidx={stats.get('n_new_knownidx', 0)} "
                        f"ndir={stats.get('n_new_direct', 0)} "
                        f"ogt={stats.get('u_owner_gt', 0)} obg={stats.get('u_owner_bg', 0)} "
                        f"k{stats.get('u_pre_k', 0.0):.2f}b{stats.get('u_pre_b', 0.0):.2f} "
                        f"newcnt={stats.get('n_new_cnt', -1)}"
                        f" newsum={stats.get('n_new_sum', -1)}"
                        f" newgt5={stats.get('n_new_gt5', -1)}"
                        f" dedup={stats.get('dedup', -1)}"
                        f" dedup_bg={stats.get('dedup_bg', -1)}"
                        f" dedup_uu={stats.get('dedup_uu', -1)}")
                if step % 10 == 0:
                    _ld = loss_dict
                    logger.info(
                        f"[Loss Detail] supcon={float(_ld['supcon_loss']):.3f} "
                        f"cls={float(_ld['cls_loss']):.3f} "
                        f"kbg={float(_ld['kbg_loss']):.3f} "
                        f"ortho={float(_ld['ortho_loss']):.3f} "
                        f"push={float(_ld['push_loss']):.3f} "
                        f"consist={float(_ld['consistency_loss']):.3f} "
                        f"qp={float(_ld['qp_loss']):.3f} "
                        f"pull={float(_ld['pull_toward_loss']):.3f} "
                        f"feat_align={float(_ld['proto_feat_align_loss']):.3f} "
                        f"inv_push={float(_ld['inv_push_loss']):.3f} "
                        f"uk_sep={float(_ld.get('uk_sep_loss', 0.0)):.3f} "
                        f"uproto={float(_ld.get('uproto_loss', 0.0)):.3f} "
                        f"cpush={float(_ld['conflict_push_loss']):.3f} "
                        f"obj={float(_ld.get('obj_loss', 0.0)):.3f} "
                        f"obj_pn={stats.get('obj_pos',0)}/{stats.get('obj_neg',0)} "
                        f"obj_drop={stats.get('n_obj_dropped',0)} "
                        f"obj_unk={stats.get('n_obj_unknown',0)} "
                        f"bg_rout={stats.get('n_routed_bg',0)} "
                        f"att_ent={float(_ld['att_ent_loss']):.3f}")
                if step % 10 == 0:
                    logger.info(
                        f"[ProtoHealth] pw_sim={stats.get('known_pairwise_sim', 0.0):.3f} "
                        f"pw_max={stats.get('known_pairwise_max', 0.0):.3f} "
                        f"conflict={stats.get('known_conflict_pairs', 0)} "
                        f"u_pw={stats.get('unknown_pairwise_sim', 0.0):.3f} "
                        f"u_pwmax={stats.get('unknown_pairwise_max', 0.0):.3f} "
                        f"u_conf={stats.get('unknown_conflict_pairs', 0)} "
                        f"u_n={stats.get('n_unknown_proto', 0)} "
                        f"n_proto={stats.get('n_known_proto', 0)} "
                        f"gt_maxk={stats.get('gt_max_known_mean', 0.0):.3f} "
                        f"intra={stats.get('known_mean_intra_sim', 0.0):.3f} "
                        f"attn_ent={stats.get('attn_entropy', 1.0):.3f}")
            if n:
                logger.info(f"[Train] task={task_id} ep{epoch} avg_loss={epoch_loss / n:.4f}")
            if is_main:
                raw.save_checkpoint(os.path.join(args.save_dir, f"task{task_id}_latest.pth"),
                                    epoch, task_id)
            if _done_stop:
                break

        if is_main:
            pass
            final = os.path.join(args.save_dir, f"task{task_id}_final.pth")
            raw.save_checkpoint(final, epochs - 1, task_id)
            logger.info(f"[Train] saved {final}")
            if int(getattr(config, "UNKNOWN_SAVE_TASK", 2)) == task_id and \
                    bool(getattr(config, "UNKNOWN_SAVE_ENABLE", True)):
                raw.dump_unknown_cands(args.save_dir)
        if _done_stop:
            break
        if is_dist:
            dist.barrier()

    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
