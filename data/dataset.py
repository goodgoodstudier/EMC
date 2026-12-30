import os
import logging
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import xml.etree.ElementTree as ET
from config.config import config
from config.config import Config

logger = logging.getLogger(__name__)

class CustomDataset(Dataset):
    def __init__(self, root_dir, annotations_file, transform=None, dataset_type='voc', task_id=None):
        self.root_dir = root_dir
        self.annotations_file = annotations_file
        self.transform = transform
        self.dataset_type = dataset_type.lower()
        self.task_id = task_id
        self._cache_prefix = f"{root_dir}|{annotations_file}|{dataset_type}|{task_id}"
        self._parsed_boxes_cache = {}
        self._debug_count = 0
        
        self._name_to_global = Config.get_name_to_global()
        self._coco_id_to_global = Config.get_coco_id_to_global()
        self._benchmark = Config.get_benchmark()
        
        if self.task_id is not None:
            categories = Config.get_task_categories(self.task_id)
            self.valid_categories = set(categories)
            class_names = Config.get_task_class_names(self.task_id)
            logger.info(f"[Benchmark:{self._benchmark}] 任务ID {self.task_id} - 有效全局类别: {len(self.valid_categories)} 个")
            logger.info(f"  类别: {class_names}")

        if self.dataset_type == 'voc':
            anno_suffix = '.xml'
        elif self.dataset_type == 'coco':
            anno_suffix = '.txt'
        else:
            raise ValueError(f"dataset_type must be 'voc' or 'coco', got {dataset_type}")

        self.images = []
        self.annotations = []

        for ann_fname in os.listdir(annotations_file):
            if not ann_fname.endswith(anno_suffix):
                continue
            base = os.path.splitext(ann_fname)[0]
            ann_path = os.path.join(annotations_file, ann_fname)
            
            img_path = None
            for ext in ['.jpg', '.png', '.jpeg']:
                candidate = os.path.join(root_dir, base + ext)
                if os.path.exists(candidate):
                    img_path = candidate
                    break
            if img_path is None:
                continue

            if self.task_id is not None:
                boxes = self._parse_annotation_with_cache(ann_path, base, force_parse=True)
                if boxes:
                    self._parsed_boxes_cache[base] = boxes
                    self.images.append(img_path)
                    self.annotations.append(ann_path)
            else:
                self.images.append(img_path)
                self.annotations.append(ann_path)

        logger.info(f"从目录 {root_dir} 加载图片，数据集类型: {self.dataset_type}")
        logger.info(f"数据校验：标注文件 {len(os.listdir(annotations_file))} → 有效样本 {len(self.images)}")
        
    def _parse_annotation_with_cache(self, ann_path, base, force_parse=False):
        cache_key = f"{self._cache_prefix}|{base}"
        if cache_key in self._parsed_boxes_cache:
            return self._parsed_boxes_cache[cache_key]
        
        if self.dataset_type == 'voc':
            boxes = self._parse_voc_annotation(ann_path)
        else:
            boxes = self._parse_coco_annotation(ann_path)
        
        self._parsed_boxes_cache[cache_key] = boxes
        return boxes

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        ann_path = self.annotations[idx]
        base = os.path.splitext(os.path.basename(ann_path))[0]
        
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.warning(f"Failed to load image {img_path}: {e}, using black image")
            img = Image.new('RGB', (config.IMAGE_SIZE, config.IMAGE_SIZE), color=(0,0,0))

        orig_w, orig_h = img.size
        target_w, target_h = config.IMAGE_SIZE, config.IMAGE_SIZE
        if orig_w > 0 and orig_h > 0:
            scale_x = target_w / orig_w
            scale_y = target_h / orig_h
        else:
            scale_x, scale_y = 1.0, 1.0

        if self.transform:
            img = self.transform(img)

        cache_key = f"{self._cache_prefix}|{base}"
        if cache_key in self._parsed_boxes_cache:
            boxes = self._parsed_boxes_cache[cache_key]
        else:
            if self.dataset_type == 'voc':
                boxes = self._parse_voc_annotation(ann_path)
            else:
                boxes = self._parse_coco_annotation(ann_path)
            self._parsed_boxes_cache[cache_key] = boxes

        scaled_boxes = []
        for box in boxes:
            xmin, ymin, xmax, ymax, label = box
            scaled_boxes.append([
                xmin * scale_x,
                ymin * scale_y,
                xmax * scale_x,
                ymax * scale_y,
                label
            ])

        target = torch.tensor(scaled_boxes, dtype=torch.float32) if scaled_boxes else torch.zeros((0, 5), dtype=torch.float32)
        
        if self._debug_count < 10:
            self._debug_count += 1
            if len(scaled_boxes) > 0:
                gt_min_x = min(b[0] for b in scaled_boxes)
                gt_min_y = min(b[1] for b in scaled_boxes)
                gt_max_x = max(b[2] for b in scaled_boxes)
                gt_max_y = max(b[3] for b in scaled_boxes)
                gt_sizes = [(b[2]-b[0], b[3]-b[1]) for b in scaled_boxes]
                min_size_w = min(s[0] for s in gt_sizes)
                min_size_h = min(s[1] for s in gt_sizes)
                max_size_w = max(s[0] for s in gt_sizes)
                max_size_h = max(s[1] for s in gt_sizes)
                logger.debug(f"[Dataset DEBUG] idx={idx}, img={img_path}")
                logger.debug(f"  orig_size: {orig_w}x{orig_h}, scale: ({scale_x:.3f}, {scale_y:.3f})")
                logger.debug(f"  GT boxes: {len(scaled_boxes)} boxes")
                logger.debug(f"  GT range: [{gt_min_x:.1f}, {gt_min_y:.1f}, {gt_max_x:.1f}, {gt_max_y:.1f}]")
                logger.debug(f"  GT sizes: min={min_size_w:.1f}x{min_size_h:.1f}, max={max_size_w:.1f}x{max_size_h:.1f}")
                if len(scaled_boxes) <= 3:
                    for i, box in enumerate(scaled_boxes):
                        logger.debug(f"    GT[{i}]: [{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}] label={box[4]}")
        
        return img, target, img_path

    def _parse_voc_annotation(self, ann_path):
        boxes = []
        try:
            tree = ET.parse(ann_path)
            root = tree.getroot()
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name not in self._name_to_global:
                    continue
                global_idx = self._name_to_global[name]
                if self.task_id is not None and global_idx not in self.valid_categories:
                    continue
                bndbox = obj.find('bndbox')
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)
                if xmax > xmin + 1e-6 and ymax > ymin + 1e-6:
                    boxes.append([xmin, ymin, xmax, ymax, global_idx])
        except Exception as e:
            logger.error(f"Error parsing VOC annotation {ann_path}: {e}")
        return boxes

    def _parse_coco_annotation(self, ann_path):
        boxes = []
        try:
            with open(ann_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        coco_id = int(parts[0])
                        if coco_id not in self._coco_id_to_global:
                            continue
                        global_idx = self._coco_id_to_global[coco_id]
                        if self.task_id is not None and global_idx not in self.valid_categories:
                            continue
                        x1, y1, x2, y2 = map(float, parts[1:])
                        if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
                            boxes.append([x1, y1, x2, y2, global_idx])
        except Exception as e:
            logger.error(f"Error parsing COCO annotation {ann_path}: {e}")
        return boxes
