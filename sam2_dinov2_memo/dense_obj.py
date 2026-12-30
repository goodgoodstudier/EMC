"""Dense class-agnostic objectness head（只判"是不是物体"，不判类）。

接在冻结 DINOv2 的 patch 特征图（stride 14）上，上采样到 stride 7，
输出物体性 heatmap + ltrb 边界回归，用于替代点网格提案：先把框找出来，
再交给 SAM2 框提示出掩码，掩码/特征/三库路由完全沿用 MEMO。

设计约束：
- 不引入类别监督，标签只来自 GT 框的"有无"，因此不泄漏任务类别；
- 训练时骨干全冻结（no_grad），只训练 head；
- 单尺度 stride 7 用于覆盖 M-OWODB 的未知目标。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseObjectnessHead(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, upsample=2):
        super().__init__()
        self.upsample = upsample
        self.reduce = nn.Sequential(
            nn.Conv2d(in_dim, hidden, 1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        if upsample == 2:
            self.up = nn.Sequential(
                nn.ConvTranspose2d(hidden, hidden, 2, stride=2),
                nn.GroupNorm(8, hidden),
                nn.GELU(),
            )
        else:
            self.up = nn.Identity()
        self.stem = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.obj = nn.Conv2d(hidden, 1, 3, padding=1)
        self.reg = nn.Conv2d(hidden, 4, 3, padding=1)
        nn.init.constant_(self.obj.bias, -2.0)
        nn.init.normal_(self.reg.weight, std=1e-4)
        nn.init.constant_(self.reg.bias, 1.0)

    def forward(self, feat):
        """feat: [B,C,Hp,Wp] -> obj_logit [B,1,h,w], ltrb [B,4,h,w]（stride=7 单位）。"""
        x = self.reduce(feat)
        x = self.up(x)
        x = self.stem(x)
        return self.obj(x), F.relu(self.reg(x))


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """logits/targets 同形状；targets ∈ {0,1,-1}，-1 忽略。"""
    valid = targets >= 0
    if valid.sum() == 0:
        return logits.sum() * 0.0
    lg = logits[valid]
    tg = targets[valid]
    p = torch.sigmoid(lg)
    ce = F.binary_cross_entropy_with_logits(lg, tg, reduction='none')
    pt = p * tg + (1 - p) * (1 - tg)
    at = alpha * tg + (1 - alpha) * (1 - tg)
    return (at * (1 - pt).pow(gamma) * ce).sum() / tg.sum().clamp(min=1.0)


def giou_loss(pred, target):
    """pred/target: [N,4] xyxy。"""
    if pred.numel() == 0:
        return pred.sum() * 0.0
    x1 = torch.max(pred[:, 0], target[:, 0])
    y1 = torch.max(pred[:, 1], target[:, 1])
    x2 = torch.min(pred[:, 2], target[:, 2])
    y2 = torch.min(pred[:, 3], target[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    ap = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    ag = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    union = ap + ag - inter + 1e-6
    iou = inter / union
    x1c = torch.min(pred[:, 0], target[:, 0]); y1c = torch.min(pred[:, 1], target[:, 1])
    x2c = torch.max(pred[:, 2], target[:, 2]); y2c = torch.max(pred[:, 3], target[:, 3])
    ac = (x2c - x1c).clamp(min=0) * (y2c - y1c).clamp(min=0)
    giou = iou - (ac - union) / (ac + 1e-6)
    pcx = (pred[:, 0] + pred[:, 2]) / 2; pcy = (pred[:, 1] + pred[:, 3]) / 2
    tcx = (target[:, 0] + target[:, 2]) / 2; tcy = (target[:, 1] + target[:, 3]) / 2
    c2 = ((x2c - x1c).pow(2) + (y2c - y1c).pow(2)).clamp(min=1e-6)
    rho2 = ((pcx - tcx).pow(2) + (pcy - tcy).pow(2))
    return (1 - giou + 0.5 * rho2 / c2).mean()


def assign_targets(gt_boxes, Hp, Wp, stride, radius=1.5):
    """FCOS 式中心分配。返回 obj_target[Hp,Wp]∈{0,1,-1}、reg_target[4,Hp,Wp]、
    reg_mask[Hp,Wp]。

    gt_boxes: [N,4] 图像像素坐标 xyxy（已裁剪到图像内）。
    stride: 输出格点对应的像素步长。
    """
    obj_t = torch.zeros(Hp, Wp)
    reg_t = torch.zeros(4, Hp, Wp)
    reg_m = torch.zeros(Hp, Wp)
    if gt_boxes is None or len(gt_boxes) == 0:
        return obj_t, reg_t, reg_m
    gt = gt_boxes.float()
    cx = (gt[:, 0] + gt[:, 2]) / 2
    cy = (gt[:, 1] + gt[:, 3]) / 2
    area = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    best_area = torch.full((Hp, Wp), float('inf'))
    for i in range(gt.size(0)):
        gx, gy = cx[i] / stride, cy[i] / stride
        r = radius
        x0, x1 = int(max(0, gx - r)), int(min(Wp - 1, gx + r))
        y0, y1 = int(max(0, gy - r)), int(min(Hp - 1, gy + r))
        for yy in range(y0, y1 + 1):
            for xx in range(x0, x1 + 1):
                if area[i] <= best_area[yy, xx]:
                    best_area[yy, xx] = area[i]
                    px = (xx + 0.5) * stride
                    py = (yy + 0.5) * stride
                    l = (px - gt[i, 0]) / stride
                    t = (py - gt[i, 1]) / stride
                    rr = (gt[i, 2] - px) / stride
                    bb = (gt[i, 3] - py) / stride
                    if min(l, t, rr, bb) < 0:
                        obj_t[yy, xx] = -1
                        reg_m[yy, xx] = 0
                        continue
                    reg_t[:, yy, xx] = torch.tensor([l, t, rr, bb])
                    obj_t[yy, xx] = 1
                    reg_m[yy, xx] = 1
    return obj_t, reg_t, reg_m


@torch.no_grad()
def decode_boxes(obj_logit, ltrb, stride, score_thr=0.25, topk=200,
                 img_hw=None, min_area=30, max_ratio=8.0, nms=0.7):
    """heatmap -> 候选框。返回 [N,4] xyxy 与得分 [N]。"""
    obj = torch.sigmoid(obj_logit)[0, 0]
    l, t, r, b = ltrb[0]
    pool = F.max_pool2d(obj[None, None], 3, stride=1, padding=1)[0, 0]
    peaks = (obj >= pool - 1e-6) & (obj >= score_thr)
    ys, xs = torch.where(peaks)
    if ys.numel() == 0:
        return torch.zeros(0, 4), torch.zeros(0)
    scores = obj[ys, xs]
    if scores.numel() > topk:
        order = torch.argsort(scores, descending=True)[:topk]
        ys, xs, scores = ys[order], xs[order], scores[order]
    cx = (xs.float() + 0.5) * stride
    cy = (ys.float() + 0.5) * stride
    boxes = torch.stack([
        cx - l[ys, xs] * stride, cy - t[ys, xs] * stride,
        cx + r[ys, xs] * stride, cy + b[ys, xs] * stride,
    ], dim=1)
    if img_hw is not None:
        H, W = img_hw
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, W)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, H)
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    keep = (bw > 0) & (bh > 0) & (bw * bh >= min_area) & (bw / bh.clamp(min=1) < max_ratio) \
        & (bh / bw.clamp(min=1) < max_ratio)
    boxes, scores = boxes[keep], scores[keep]
    if boxes.numel() == 0:
        return boxes, scores
    order = torch.argsort(scores, descending=True)
    boxes, scores = boxes[order], scores[order]
    keep_idx = []
    while order.numel() > 0:
        i = order[0].item()
        keep_idx.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.max(boxes[i, 0], boxes[rest, 0])
        yy1 = torch.max(boxes[i, 1], boxes[rest, 1])
        xx2 = torch.min(boxes[i, 2], boxes[rest, 2])
        yy2 = torch.min(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        ar = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        ov = inter / (ai + ar - inter + 1e-6)
        order = rest[ov < nms]
    return boxes[keep_idx], scores[keep_idx]
