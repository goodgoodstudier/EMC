"""学习式物体性头（class-agnostic objectness）。

只判"这块候选是物体还是背景"，不判类别，因此不泄漏任务类别信息。
输入为投影前的 mask-pooled 特征 z（D 维），输出一个 logit。
标签全部由 GT 自动生成：
    GT 框 / 与 GT IoU>=0.5 的候选       -> 1
    与 GT IoU<0.1 的候选、网格/边角背景 -> 0
    0.1<=IoU<0.5                        -> 忽略(-1)
"""
import torch
import torch.nn as nn


class ObjectnessHead(nn.Module):
    def __init__(self, in_dim, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, z):
        """z: [N,D] -> logits [N]"""
        return self.net(z).squeeze(-1)


class ThingnessPrior(nn.Module):
    """冻结的 COCO-80 thingness 复核层（线性 LogisticRegression on L2 归一化特征）。

    与 ObjectnessHead 的区别：后者只在当前任务已知类 GT 上训练，对"未见过的新类物体"
    有结构盲区（训练时新类不在 GT => 被标 0=背景 => 低物体性）。本层用 COCO-80 全部 80 类
    （class-agnostic thing/stuff）离线训练，**认识新类物体**，故作为 obj_head 之后的
    复核层，专门救回被判成背景的新类物体。**必须冻结**（微调会重新引入新类盲区）。

    输入为投影前 mask-pooled 特征 z:[N,D]（未归一化亦可，内部做 L2 norm），输出 logit:[N]。
    """

    def __init__(self, coef, bias):
        super().__init__()
        if not isinstance(coef, torch.Tensor):
            coef = torch.as_tensor(coef, dtype=torch.float32)
        if not isinstance(bias, torch.Tensor):
            bias = torch.as_tensor(bias, dtype=torch.float32)
        self.register_buffer('coef', coef.float())
        self.register_buffer('bias', bias.float().reshape(1))

    def forward(self, z):
        zn = z / (z.norm(dim=-1, keepdim=True) + 1e-9)
        return (zn @ self.coef + self.bias).reshape(-1)


class DualThingnessMLP(nn.Module):
    """Frozen dual-view thingness MLP.

    Input [N, 1541] = concat(whole518_L2[1024], crop224_mask_feats_L2[512], geom[5]).
    Architecture: Linear(in,256) -> GELU -> Dropout -> Linear(256,1), with no
    input LayerNorm. Forward returns sigmoid probabilities in [0, 1].
    """

    def __init__(self, in_dim, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, z):
        return torch.sigmoid(self.net(z)).reshape(-1)


def obj_label_from_iou(box, gt_boxes, pos_thr=0.5, neg_thr=0.1):
    """单个候选框对一组 GT 框的物体性标签。返回 1/0/-1(忽略)。"""
    if gt_boxes is None or len(gt_boxes) == 0:
        return -1
    best = 0.0
    for g in gt_boxes:
        x1 = max(box[0], g[0]); y1 = max(box[1], g[1])
        x2 = min(box[2], g[2]); y2 = min(box[3], g[3])
        iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
        inter = iw * ih
        if inter <= 0:
            continue
        ua = ((box[2] - box[0]) * (box[3] - box[1])
              + (g[2] - g[0]) * (g[3] - g[1]) - inter)
        if ua <= 0:
            continue
        best = max(best, inter / ua)
    if best >= pos_thr:
        return 1
    if best < neg_thr:
        return 0
    return -1


def objectness_loss(logits, labels, pos_weight=2.0, neg_pos_ratio=None,
                    hard_neg=True):
    """labels: list/tensor of 1/0/-1；只对 0/1 计损失。

    neg_pos_ratio: 负样本最多保留 neg_pos_ratio * 正样本数；None=不截断。
    hard_neg: True 时按当前 logit 选最难的负样本（背景里最像物体的），
              其余负样本不参与本步梯度；False 时随机采样。
    只有正样本或只有负样本时返回 0：单边 BCE 会把头推成常数，
    这正是 obj_neg=0 时 obj 头“没学到”的原因。
    """
    if isinstance(labels, (list, tuple)):
        labels = torch.as_tensor(labels, dtype=torch.float32, device=logits.device)
    labels = labels.to(device=logits.device, dtype=torch.float32)
    pos_idx = (labels == 1).nonzero(as_tuple=False).squeeze(1)
    neg_idx = (labels == 0).nonzero(as_tuple=False).squeeze(1)
    if pos_idx.numel() == 0 or neg_idx.numel() == 0:
        return logits.sum() * 0.0

    if neg_pos_ratio is not None and neg_pos_ratio > 0:
        max_neg = int(pos_idx.numel() * float(neg_pos_ratio))
        if neg_idx.numel() > max_neg:
            if hard_neg:
                neg_logits = logits[neg_idx].detach()
                order = torch.argsort(neg_logits, descending=True)[:max_neg]
                neg_idx = neg_idx[order]
            else:
                perm = torch.randperm(neg_idx.numel(), device=neg_idx.device)[:max_neg]
                neg_idx = neg_idx[perm]

    sel = torch.cat([pos_idx, neg_idx], dim=0)
    pw = torch.tensor([pos_weight], dtype=torch.float32, device=logits.device)
    return nn.functional.binary_cross_entropy_with_logits(
        logits[sel], labels[sel], pos_weight=pw)
