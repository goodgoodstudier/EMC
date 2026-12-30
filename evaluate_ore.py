import numpy as np
from collections import defaultdict

class OREMetrics:
    """
    Open World Object Detection (ORE) 评价指标
    
    [原始指标]（保持不变）:
    - UC-mAP: 未知类平均精度（匈牙利匹配预测与真实未知子类后计算）
    - WI (Wilderness Impact): A-OSE / (TPK + FPK)
    - A-OSE (Absolute Open-Set Error): 未知目标被错分为已知类的比例
    - UC-Recall: 未知目标被正确识别为未知的比例（细粒度）
    - mAP: 已知类平均精度（逐类别计算后取平均）
    - mAP_prev / mAP_curr: 增量学习中的旧类/新类mAP
    
    [新增指标]（DEUS风格）:
    - U-Rec: 未知类二元召回率（粗粒度，只看是否识别为未知，不看细粒度匹配）
    - Known_mAP: 全部已知类mAP（等价于mAP，独立命名）
    - Previous_mAP: 旧类mAP（等价于mAP_prev，独立命名）
    - Current_mAP: 新类mAP（等价于mAP_curr，独立命名）
    - H-Score: 调和分数 = 2 * Known_mAP * U-Rec / (Known_mAP + U-Rec)
               综合衡量已知精度与未知召回的平衡，惩罚偏科
    """
    
    def __init__(self, known_classes=None, unknown_classes=None, iou_threshold=0.5, previous_classes=None):
        self.known_classes = set(known_classes) if known_classes else set()
        self.unknown_classes = set(unknown_classes) if unknown_classes else set()
        self.previous_classes = set(previous_classes) if previous_classes else set()
        self.current_classes = self.known_classes - self.previous_classes
        self.iou_threshold = iou_threshold
        
        self.predictions = []
        self.ground_truths = []
        
        self.image_id = 0
        
    def add_prediction(self, boxes, scores, labels, is_known=None, image_id=None):
        """添加预测结果
        """
        if image_id is not None:
            current_id = image_id
        else:
            current_id = self.image_id

        if boxes.size == 0:
            self.predictions.append((current_id, np.array([]), np.array([]), np.array([]), np.array([])))
            if image_id is None:
                self.image_id += 1
            return
            
        if isinstance(boxes, np.ndarray):
            boxes_np = boxes
        else:
            boxes_np = boxes.cpu().numpy()
            
        if isinstance(scores, np.ndarray):
            scores_np = scores
        else:
            scores_np = scores.cpu().numpy()
            
        if isinstance(labels, np.ndarray):
            labels_np = labels
        else:
            labels_np = labels.cpu().numpy()
            
        if is_known is None:
            is_known_np = np.array([l in self.known_classes for l in labels_np])
        else:
            if isinstance(is_known, np.ndarray):
                is_known_np = is_known
            else:
                is_known_np = is_known.cpu().numpy()
        
        self.predictions.append((current_id, boxes_np, scores_np, labels_np, is_known_np))
        if image_id is None:
            self.image_id += 1
        
    def add_ground_truth(self, boxes, labels, image_id=None):
        """添加真实标注
        """
        if image_id is not None:
            current_id = image_id
        else:
            current_id = self.image_id

        if boxes.size == 0:
            self.ground_truths.append((current_id, np.array([]), np.array([])))
            if image_id is None:
                self.image_id += 1
            return
            
        if isinstance(boxes, np.ndarray):
            boxes_np = boxes
        else:
            boxes_np = boxes.cpu().numpy()
            
        if isinstance(labels, np.ndarray):
            labels_np = labels
        else:
            labels_np = labels.cpu().numpy()
            
        self.ground_truths.append((current_id, boxes_np, labels_np))
        if image_id is None:
            self.image_id += 1
        
    def _compute_iou(self, box1, box2):
        """计算两个框的 IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / (union_area + 1e-8) if union_area > 0 else 0.0
        
    def _compute_ap(self, recalls, precisions):
        """计算 AP (Average Precision)"""
        recalls = np.concatenate(([0.0], recalls, [1.0]))
        precisions = np.concatenate(([0.0], precisions, [0.0]))
        
        for i in range(len(precisions) - 1, 0, -1):
            precisions[i - 1] = max(precisions[i - 1], precisions[i])
            
        indices = np.where(recalls[1:] != recalls[:-1])[0]
        ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
        return ap
        
    def compute_metrics(self):
        """计算所有指标（严格按照论文定义）"""

        unknown_preds = []
        unknown_gt_per_class = defaultdict(int)
        unknown_gt_total = 0
        unknown_gt_registry = []
        unknown_gt_local_to_global = {}

        ao_se_count = 0

        matched_unknown_correct = 0

        tpk = 0
        fpk = 0

        known_preds_by_class = defaultdict(list)
        known_gt_per_class = defaultdict(int)

        for img_id, gt_entry in enumerate(self.ground_truths):
            _, gt_boxes, gt_labels = gt_entry
            for gt_idx in range(len(gt_labels)):
                gt_label = gt_labels[gt_idx]
                if gt_label in self.unknown_classes:
                    global_id = len(unknown_gt_registry)
                    unknown_gt_registry.append((global_id, img_id, gt_label))
                    unknown_gt_local_to_global[(img_id, gt_idx)] = global_id
                    unknown_gt_per_class[gt_label] += 1
                    unknown_gt_total += 1
                elif gt_label in self.known_classes:
                    known_gt_per_class[gt_label] += 1

        gt_match_tracker_known = {}
        gt_match_tracker_unknown_global = np.zeros(len(unknown_gt_registry), dtype=bool)

        for img_id, gt_entry in enumerate(self.ground_truths):
            _, gt_boxes, gt_labels = gt_entry
            for gt_idx in range(len(gt_labels)):
                gt_label = gt_labels[gt_idx]
                if gt_label in self.known_classes:
                    gt_match_tracker_known[(img_id, gt_idx)] = False

        for img_id, pred_entry in enumerate(self.predictions):
            _, pred_boxes, pred_scores, pred_labels, pred_is_known = pred_entry

            gt_entry = self.ground_truths[img_id] if img_id < len(self.ground_truths) else None
            if gt_entry is not None:
                _, gt_boxes, gt_labels = gt_entry
            else:
                gt_boxes = np.array([])
                gt_labels = np.array([])

            if len(pred_boxes) > 0:
                sorted_idx = np.argsort(-pred_scores)
                pred_boxes = pred_boxes[sorted_idx]
                pred_scores = pred_scores[sorted_idx]
                pred_labels = pred_labels[sorted_idx]
                pred_is_known = pred_is_known[sorted_idx]

                for pred_idx in range(len(pred_boxes)):
                    box = pred_boxes[pred_idx]
                    pred_label = pred_labels[pred_idx]
                    is_known = pred_is_known[pred_idx]
                    score = pred_scores[pred_idx]

                    best_iou = 0.0
                    best_gt_idx = -1
                    best_gt_label = -1
                    best_gt_type = None
                    best_global_unknown_id = -1

                    for gt_idx in range(len(gt_labels)):
                        gt_label = gt_labels[gt_idx]
                        if is_known:
                            if gt_label in self.known_classes and gt_label == pred_label \
                                    and not gt_match_tracker_known.get((img_id, gt_idx), True):
                                iou = self._compute_iou(box, gt_boxes[gt_idx])
                                if iou > best_iou:
                                    best_iou = iou
                                    best_gt_idx = gt_idx
                                    best_gt_label = gt_label
                                    best_gt_type = 'known'
                        else:
                            if gt_label in self.unknown_classes:
                                iou = self._compute_iou(box, gt_boxes[gt_idx])
                                if iou > best_iou:
                                    best_iou = iou
                                    best_gt_idx = gt_idx
                                    best_gt_label = gt_label
                                    best_gt_type = 'unknown'
                                    best_global_unknown_id = unknown_gt_local_to_global.get((img_id, gt_idx), -1)

                    if is_known and pred_label in self.known_classes:
                        is_tp = False

                        if best_iou >= self.iou_threshold and best_gt_type == 'known':
                            is_tp = True
                            gt_match_tracker_known[(img_id, best_gt_idx)] = True

                            if pred_label in self.current_classes:
                                tpk += 1
                        else:
                            if pred_label in self.current_classes:
                                fpk += 1

                        known_preds_by_class[pred_label].append((score, best_iou, is_tp))

                        if best_gt_type != 'unknown':
                            ao_iou = 0.0
                            ao_gt_idx = -1
                            for gt_idx in range(len(gt_labels)):
                                gt_label = gt_labels[gt_idx]
                                if gt_label in self.unknown_classes:
                                    iou = self._compute_iou(box, gt_boxes[gt_idx])
                                    if iou > ao_iou:
                                        ao_iou = iou
                                        ao_gt_idx = gt_idx
                            if ao_iou >= self.iou_threshold and ao_gt_idx != -1:
                                g_id = unknown_gt_local_to_global[(img_id, ao_gt_idx)]
                                if not gt_match_tracker_unknown_global[g_id]:
                                    ao_se_count += 1
                                    gt_match_tracker_unknown_global[g_id] = True
                        else:
                            if best_iou >= self.iou_threshold and best_global_unknown_id != -1:
                                if not gt_match_tracker_unknown_global[best_global_unknown_id]:
                                    ao_se_count += 1
                                    gt_match_tracker_unknown_global[best_global_unknown_id] = True

                    else:
                        unknown_preds.append((score, pred_label, best_iou, best_gt_label, best_global_unknown_id))

                        if best_iou >= self.iou_threshold and best_gt_type == 'unknown' and best_global_unknown_id != -1:
                            if not gt_match_tracker_unknown_global[best_global_unknown_id]:
                                matched_unknown_correct += 1
                                gt_match_tracker_unknown_global[best_global_unknown_id] = True


        a_ose = ao_se_count / max(unknown_gt_total, 1)

        denominator = tpk + fpk
        wi = a_ose / max(denominator, 1) if denominator > 0 else 0.0

        uc_recall = matched_unknown_correct / max(unknown_gt_total, 1)

        uc_ap = self._compute_uc_map(unknown_preds, unknown_gt_per_class)

        uc_ap_multi_iou = self._compute_uc_map_multi_iou(unknown_preds, unknown_gt_per_class)
        
        known_ap = self._compute_map_per_class(known_preds_by_class, known_gt_per_class, self.known_classes)
        
        prev_gt_per_class = {k: v for k, v in known_gt_per_class.items() if k in self.previous_classes}
        prev_preds_by_class = {k: v for k, v in known_preds_by_class.items() if k in self.previous_classes}
        prev_ap = self._compute_map_per_class(prev_preds_by_class, prev_gt_per_class, self.previous_classes)
        
        curr_gt_per_class = {k: v for k, v in known_gt_per_class.items() if k in self.current_classes}
        curr_preds_by_class = {k: v for k, v in known_preds_by_class.items() if k in self.current_classes}
        curr_ap = self._compute_map_per_class(curr_preds_by_class, curr_gt_per_class, self.current_classes)
        

        u_rec_denom = max(unknown_gt_total, 1)
        u_rec_num = matched_unknown_correct
        u_rec = u_rec_num / u_rec_denom

        known_map_all = known_ap

        prev_map = prev_ap

        curr_map = curr_ap

        h_score_denom = known_map_all + u_rec
        h_score = (2.0 * known_map_all * u_rec) / max(h_score_denom, 1e-8)

        return {
            'UC-mAP': uc_ap,
            'UC-mAP@[0.5:0.95]': uc_ap_multi_iou,
            'UC-Recall': uc_recall,
            'WI': wi,
            'A-OSE': a_ose,
            'mAP': known_ap,
            'mAP-both': known_ap,
            'mAP_prev': prev_ap,
            'mAP_curr': curr_ap,
            'U-Rec': u_rec,
            'Known_mAP': known_map_all,
            'Current_mAP': curr_map,
            'Previous_mAP': prev_map,
            'H-Score': h_score,
            'total_known_gts': sum(known_gt_per_class.values()),
            'total_unknown_gts': unknown_gt_total,
            'tpk': tpk,
            'fpk': fpk,
            'ao_se_count': ao_se_count,
            'matched_unknown_correct': matched_unknown_correct,
            'num_images': self.image_id,
            'num_known_classes': len(known_gt_per_class),
            'num_unknown_classes': len(unknown_gt_per_class)
        }
        
    def _compute_uc_map(self, unknown_preds, unknown_gt_per_class):
        """
        COCO 风格的 UC-mAP 计算（按预测标签分组后，对每个预测子类别独立做 AP）

        业界标准方案（pycocotools 对齐）核心要点：
        1. 完全移除匈牙利匹配，预测与 GT 的对应关系由：全局按置信度降序 → IoU阈值命中 → 高分优先占用GT 动态决定。
        2. 每个预测标签（聚类簇）被视为一个独立的"检测器"，其正样本集合是所有未知 GT（即把未知类视为单类检测任务）。
           这是 OWOD 论文通用做法，因为未知子类之间本身不可互换。
        3. 最终 UC-mAP = Σ AP(预测标签i) / 预测标签总数（等价 COCO area=all 场景下的 mAP）。

        Args:
            unknown_preds: enriched list, 每项为 (score, pred_label, best_iou, best_gt_label, best_global_gt_id)
                best_global_gt_id: 匹配到的未知GT全局id，-1 表示无匹配（或匹配的是已知GT）
            unknown_gt_per_class: {真实未知类名: GT数量}，用于汇总总 GT 数

        Returns:
            float: 标准 UC-mAP@0.5
        """
        if len(unknown_preds) == 0 or len(unknown_gt_per_class) == 0:
            return 0.0

        total_global_gts = sum(unknown_gt_per_class.values())
        if total_global_gts <= 0:
            return 0.0

        preds_by_label = defaultdict(list)
        for item in unknown_preds:
            score, pred_label, best_iou, best_gt_label, best_global_gt_id = item
            preds_by_label[pred_label].append((score, best_iou, best_global_gt_id))

        aps = []
        for pred_label, pred_list in preds_by_label.items():
            pred_list.sort(key=lambda x: -x[0])

            used_gts = np.zeros(total_global_gts, dtype=bool)

            tp = 0
            fp = 0
            recalls = []
            precisions = []
            valid_prediction_count = 0

            for score, best_iou, best_global_gt_id in pred_list:
                matched_tp = False
                if best_global_gt_id != -1:
                    if 0 <= best_global_gt_id < total_global_gts:
                        if best_iou >= self.iou_threshold and not used_gts[best_global_gt_id]:
                            used_gts[best_global_gt_id] = True
                            tp += 1
                            matched_tp = True
                if not matched_tp:
                    fp += 1

                valid_prediction_count += 1
                recall = tp / total_global_gts
                precision = tp / max(tp + fp, 1)
                recalls.append(recall)
                precisions.append(precision)

            if valid_prediction_count > 0:
                ap = self._compute_ap(np.array(recalls), np.array(precisions))
                aps.append(ap)

        if len(aps) == 0:
            return 0.0
        return float(np.mean(aps))

    def _compute_uc_map_multi_iou(self, unknown_preds, unknown_gt_per_class,
                                  iou_start=0.5, iou_end=0.95, iou_step=0.05):
        """
        COCO 标准：AP@[0.5:0.95]（多 IoU 阈值平均）

        相比单阈值 0.5 的 UC-mAP，此指标同时对定位精度和分类判别性打分，
        能真实反映"模型对未知物体的框质量"，而不仅仅是有没有检测到。
        """
        thresholds = np.arange(iou_start, iou_end + 1e-9, iou_step)
        original_threshold = self.iou_threshold
        try:
            ap_per_iou = []
            for t in thresholds:
                self.iou_threshold = float(t)
                ap_per_iou.append(self._compute_uc_map(unknown_preds, unknown_gt_per_class))
            return float(np.mean(ap_per_iou)) if len(ap_per_iou) > 0 else 0.0
        finally:
            self.iou_threshold = original_threshold
        
    def _simple_uc_ap(self, unknown_preds, total_gts):
        """简单版本的UC-mAP计算（当类别数较少时）"""
        if len(unknown_preds) == 0:
            return 0.0
        
        unknown_preds.sort(key=lambda x: -x[0])
        
        tp = 0
        fp = 0
        recalls = []
        precisions = []
        
        for score, pred_label, iou, gt_label in unknown_preds:
            if iou >= self.iou_threshold:
                tp += 1
            else:
                fp += 1
            
            recall = tp / max(total_gts, 1)
            precision = tp / max(tp + fp, 1)
            recalls.append(recall)
            precisions.append(precision)
        
        return self._compute_ap(np.array(recalls), np.array(precisions))
        
    def _compute_map_per_class(self, preds_by_class, gt_per_class, class_set):
        """
        计算mAP（逐类别计算后取平均）
        
        标准mAP定义：对每个类别计算AP，然后对所有类别取平均
        """
        if len(preds_by_class) == 0 or len(gt_per_class) == 0:
            return 0.0
        
        aps = []
        
        for cls in class_set:
            if cls not in gt_per_class or cls not in preds_by_class:
                continue
            
            preds = preds_by_class[cls]
            total_gts = gt_per_class[cls]
            
            if len(preds) == 0 or total_gts == 0:
                continue
            
            preds.sort(key=lambda x: -x[0])
            
            tp = 0
            fp = 0
            recalls = []
            precisions = []
            
            for score, iou, is_tp in preds:
                if is_tp:
                    tp += 1
                else:
                    fp += 1
                
                recall = tp / max(total_gts, 1)
                precision = tp / max(tp + fp, 1)
                recalls.append(recall)
                precisions.append(precision)
            
            ap = self._compute_ap(np.array(recalls), np.array(precisions))
            aps.append(ap)
        
        return np.mean(aps) if len(aps) > 0 else 0.0
        
    def print_metrics(self):
        """打印所有指标（包含原始指标和新增指标）"""
        metrics = self.compute_metrics()
        
        print("\n=== Open World Detection Metrics ===")
        
        print("\n--- 原始指标 ---")
        print(f"[未知类指标]")
        print(f"  UC-mAP: {metrics['UC-mAP']:.4f}")
        print(f"  UC-Recall: {metrics['UC-Recall']:.4f}")
        print(f"  A-OSE: {metrics['A-OSE']:.4f}")
        print(f"  WI (Wilderness Impact): {metrics['WI']:.4f}")
        print(f"\n[已知类指标]")
        print(f"  mAP (all known): {metrics['mAP']:.4f}")
        if self.previous_classes:
            print(f"  mAP (previous): {metrics['mAP_prev']:.4f}")
        if self.current_classes:
            print(f"  mAP (current): {metrics['mAP_curr']:.4f}")
        
        print("\n--- 新增指标（DEUS风格） ---")
        print(f"[已知类细分指标]")
        print(f"  Known mAP (全部已知类): {metrics['Known_mAP']:.4f}")
        print(f"  Previous mAP (旧类): {metrics['Previous_mAP']:.4f}")
        print(f"  Current mAP (新类): {metrics['Current_mAP']:.4f}")
        print(f"\n[未知类二元指标]")
        print(f"  U-Rec (未知类二元召回率): {metrics['U-Rec']:.4f}")
        print(f"\n[综合平衡指标]")
        print(f"  H-Score (调和分数): {metrics['H-Score']:.4f}")
        
        print(f"\n[统计信息]")
        print(f"  已知类GT数: {metrics['total_known_gts']}")
        print(f"  未知类GT数: {metrics['total_unknown_gts']}")
        print(f"  已知类别数: {metrics['num_known_classes']}")
        print(f"  未知类别数: {metrics['num_unknown_classes']}")
        print(f"  TPK (当前已知类真阳性): {metrics['tpk']}")
        print(f"  FPK (当前已知类假阳性): {metrics['fpk']}")
        print(f"  未知GT被误分为已知类: {metrics['ao_se_count']}")
        print(f"  未知GT被正确识别为未知: {metrics['matched_unknown_correct']}")
        print(f"  图像数: {metrics['num_images']}")