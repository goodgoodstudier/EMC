# -*- coding: utf-8 -*-
"""
MOWODBTestDataset: 官方 M-OWODB 协议 test 评估数据集（Task1 用）。
====================================================================
数据来源: M-OWODB 评测 manifest.json
  (官方 all_task_test.txt = VOC2007 test 4952 + COCO val 子集 5294)

与 CustomDataset 输出签名一致:
    __getitem__ -> (img, target, path)
      img    : [3,H,W] 0-1 tensor (resize 到 config.IMAGE_SIZE)
      target : [N,5] tensor (x1,y1,x2,y2,global_idx) 已按 resize 缩放
      path   : 图像绝对路径

GT 口径（官方评估器 parse_rec 语义）:
    label in known_classes  (0-19, Task1=VOC20)  -> known GT
    label in unknown_classes (20-79, T2+T3+T4)   -> unknown GT
"""
from __future__ import annotations

import json
import os
import logging

import torch
from PIL import Image

from config.config import config

logger = logging.getLogger(__name__)


class MOWODBTestDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_path, transform=None):
        with open(manifest_path, 'r', encoding='utf-8') as f:
            self.manifest = json.load(f)
        self.transform = transform
        self.known_classes = set(self.manifest.get('known_classes', []))
        self.unknown_classes = set(self.manifest.get('unknown_classes', []))
        self.images = self.manifest['images']
        self.images = [im for im in self.images if im.get('file_name')
                       and os.path.exists(im['file_name'])]
        logger.info(f"[MOWODBTest] {self.manifest.get('benchmark')} task="
                    f"{self.manifest.get('task')} n_images={len(self.images)} "
                    f"known={len(self.known_classes)} unknown={len(self.unknown_classes)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        im = self.images[idx]
        img_path = im['file_name']
        try:
            pil = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.warning(f"[MOWODBTest] 图像加载失败 {img_path}: {e}; 用黑图")
            pil = Image.new('RGB', (config.IMAGE_SIZE, config.IMAGE_SIZE), color=(0, 0, 0))

        orig_w, orig_h = pil.size
        scale_x = config.IMAGE_SIZE / orig_w if orig_w > 0 else 1.0
        scale_y = config.IMAGE_SIZE / orig_h if orig_h > 0 else 1.0
        if self.transform:
            img = self.transform(pil)
        else:
            img = torch.from_numpy(
                __import__('numpy').asarray(pil).copy()).permute(2, 0, 1).float() / 255.0

        boxes = []
        for b in im.get('gt', []):
            x1, y1, x2, y2, lbl = b
            if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
                boxes.append([x1 * scale_x, y1 * scale_y,
                              x2 * scale_x, y2 * scale_y, lbl])
        target = torch.tensor(boxes, dtype=torch.float32) if boxes \
            else torch.zeros((0, 5), dtype=torch.float32)
        return img, target, img_path


def _collate(batch):
    """与 train.py collate_fn 一致: images 堆叠, targets/paths 保持 list。"""
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    paths = [b[2] for b in batch]
    return images, targets, paths


def build_mowodb_test_loader(manifest_path, batch_size=1, shuffle=False):
    """返回 DataLoader（供 test.py --official 模式使用）。"""
    import torch.utils.data
    import torchvision.transforms as T
    transform = T.Compose([
        T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        T.ToTensor(),
    ])
    ds = MOWODBTestDataset(manifest_path, transform=transform)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        collate_fn=_collate)
