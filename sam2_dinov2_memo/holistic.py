# -*- coding: utf-8 -*-
"""语义不可分解检验（"整体 vs 碎片/群"判据，替代几何阈值）。

核心定义：区域 R 是整体 ⟺ 在原型库 P 下不可被语义分解，即不存在真分解 R=R1∪R2 使
    d(R1,P) + d(R2,P) < d(R,P) − τ
直觉：若 R 切成两半后两半各自"更像某个东西"的程度明显超过合起来，则 R 不是整体。

本模块不持有任何 DINOv2 / 模型 / 库对象，只做"给定特征与原型库，判断是否可分解"。
特征与库必须由调用方保证在同一空间（本仓库用 DINOv2Extractor 的 512-D 投影特征）。
"""
from __future__ import annotations

import cv2
import numpy as np


def dist_to_lib(vec, lib):
    """到最近原型的余弦距离 [0,2]。vec(512,) 与 lib(M,512) 均已 L2 归一化。"""
    if lib.shape[0] == 0:
        return 1.0
    return float(1.0 - (np.asarray(lib) @ np.asarray(vec)).max())


def semantic_gain(mask, lib, feat_fn, cut='both'):
    """把一个 mask 切成两半，返回 gain = d(R) - [d(R1)+d(R2)]。

    正例（应判整体）：单物自身切成两半，期待 gain<=0。
    负例（应判分解）：两物并集，期待 gain>0。
    返回 mean(gain)（h/v 两刀平均）；无法切分则返回 None。
    """
    dR = dist_to_lib(feat_fn(mask), lib)
    gains = []
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    if cut in ('both', 'h'):
        mid = (ys.min() + ys.max()) // 2
        A = mask.copy(); A[mid:, :] = False
        B = mask.copy(); B[:mid, :] = False
        if A.sum() and B.sum():
            gains.append(dR - (dist_to_lib(feat_fn(A), lib) +
                               dist_to_lib(feat_fn(B), lib)))
    if cut in ('both', 'v'):
        mid = (xs.min() + xs.max()) // 2
        A = mask.copy(); A[:, mid:] = False
        B = mask.copy(); B[:, :mid] = False
        if A.sum() and B.sum():
            gains.append(dR - (dist_to_lib(feat_fn(A), lib) +
                               dist_to_lib(feat_fn(B), lib)))
    return float(np.mean(gains)) if gains else None


def l2norm(X, eps=1e-8):
    X = np.asarray(X, np.float32)
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + eps)


def largest_component_ratio(m):
    """最大连通块占该掩码面积比例。挡住"啃掉一小角"的假分解。"""
    n, lab = cv2.connectedComponents(m.astype(np.uint8))
    if n <= 1:
        return 0.0
    sizes = [(lab == i).sum() for i in range(1, n)]
    tot = sum(sizes)
    return (max(sizes) / tot) if tot > 0 else 0.0


def is_proper_subset(R1, R, cont=0.9, area_frac=0.9):
    """R1 是否为 R 的真子集：≥90% 像素落在 R 内，且面积不超 R 的 90%。"""
    a1, aR = int(R1.sum()), int(R.sum())
    if a1 == 0 or aR == 0 or a1 >= area_frac * aR:
        return False
    inside = int((R1 & R).sum())
    return inside / a1 >= cont


def find_best_split(R, pool, lib, feat_fn, min_area_ratio=0.005):
    """在提议池中找使语义距离下降最多的分解。

    feat_fn(mask) -> (512,) 已归一化（须与 lib 同空间）。
    返回 (best_gain, R1, R2)；best_gain=-inf 表示无有效分解。
    """
    dR = dist_to_lib(feat_fn(R), lib)
    best_gain, best_pair = -1e9, (None, None)
    for R1 in pool:
        if not is_proper_subset(R1, R):
            continue
        R2 = R & ~R1
        aR = int(R.sum())
        if int(R2.sum()) < min_area_ratio * aR:
            continue
        if largest_component_ratio(R2) < 0.8:
            continue
        gain = dR - (dist_to_lib(feat_fn(R1), lib) + dist_to_lib(feat_fn(R2), lib))
        if gain > best_gain:
            best_gain, best_pair = gain, (R1, R2)
    return best_gain, best_pair[0], best_pair[1]


def resolve(R, pool, lib, tau, feat_fn, depth=0, max_depth=3, min_area_ratio=0.005):
    """递归：R 可分解就拆，两半各自继续；不可分解返回 [R]。"""
    if depth >= max_depth:
        return [R]
    gain, R1, R2 = find_best_split(R, pool, lib, feat_fn, min_area_ratio)
    if gain <= tau or R1 is None:
        return [R]
    return (resolve(R1, pool, lib, tau, feat_fn, depth + 1, max_depth,
                    min_area_ratio) +
            resolve(R2, pool, lib, tau, feat_fn, depth + 1, max_depth,
                    min_area_ratio))


def _box_contain(a, b):
    """子框 b 的像素落在父框 a 内的比例（结构定义 CONT）。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if bx2 - bx1 <= 0 or by2 - by1 <= 0:
        return 0.0
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    return float(ix * iy) / float((bx2 - bx1) * (by2 - by1))


def _box_area(b):
    return float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))


def boxtree_whole(items, lib, feat_fn, tau, cfg, pool=None):
    """框包含树阶段的语义改造：用 resolve() 替代 SAME 同质判据。

    对每个有 >=MIN_KIDS 个子框的父掩码 R：
      若 R 可被语义分解（resolve 返回 >1 个整体）→ 父框是一群物体，保留子框；
      否则 R 是一个物体（子框是它的部件），保留父框、丢弃子框。

    参数
      items : list[dict{seg(bool HxW), box, score}]，候选
      pool  : 全池子掩码，供 resolve 分解搜索（默认用子框集合）
    返回
      过滤后的 items 列表（父/子抉择后的最终整体）。
    """
    cont = float(getattr(cfg, 'BOXTREE_CONT', 0.90))
    ratio = float(getattr(cfg, 'BOXTREE_RATIO', 0.50))
    min_kids = int(getattr(cfg, 'BOXTREE_MIN_KIDS', 2))
    if len(items) < 2:
        return items
    boxes = [np.asarray(it['box'], dtype=np.float64) for it in items]
    segs = [np.asarray(it['seg'], dtype=bool) for it in items]
    n = len(items)
    parents = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ai, aj = _box_area(boxes[i]), _box_area(boxes[j])
            if aj <= 0 or ai <= 0:
                continue
            if aj / ai > ratio:
                continue
            if _box_contain(boxes[j], boxes[i]) >= cont:
                parents[i].append(j)
    done = set()
    out = []
    order = sorted(range(n), key=lambda k: -_box_area(boxes[k]))
    for p in order:
        if p in done:
            continue
        kids = [k for k in range(n) if p in parents[k]]
        kids = [k for k in kids if k not in done and _box_area(boxes[k]) > 0]
        if len(kids) < min_kids:
            if p not in [k for k in range(n) for _p in parents[k]]:
                out.append(items[p])
            continue
        R = segs[p]
        sub_pool = pool if pool is not None else [segs[k] for k in kids]
        res = resolve(R, sub_pool, lib, tau, feat_fn)
        if len(res) > 1:
            for k in kids:
                out.append(items[k])
                done.add(k)
        else:
            out.append(items[p])
            for k in kids:
                done.add(k)
        done.add(p)
    return out


def make_feat_fn(model, image_np, cache=None):
    """返回带缓存的 feat_fn(mask)->(512,)。cache 以掩码字节为 key（单图足够）。

    命中缓存零开销；未命中调用 model.mask_feats 单mask 前向并缓存。
    """
    cache = cache if cache is not None else {}

    def fn(mask):
        key = mask.tobytes()
        if key not in cache:
            cache[key] = model.mask_feats(image_np, [mask])[0].detach().cpu().numpy()
        return cache[key]

    return fn
