"""提议生成过滤模块（P1 质量/几何 + P2 上下文(GT 可选)），训练与推理共用同一条确定性管线。

候选四分类可拒绝原因（reason），供 [ProposalHealth] 观测：
  noise        : 碎片（过小/低objectness/占比超限）
  dup          : 与更强掩码重复（NMS）
  known_dup    : 与 GT 框重叠（训练时已有已知源覆盖）
  part         : 已知物体的部位（掩码绝大多数落在某 GT 框内）
  background   : 大块且与 GT 无重叠（喂背景库）
  object       : 候选物（未知候选池，待特征级三库归属）
语义归属（P3，依赖特征与 known/unknown/background 三库）在调用方做。
"""
from __future__ import annotations

import numpy as np
import torch

REASON_NOISE = 'noise'
REASON_DUP = 'dup'
REASON_KNOWN_DUP = 'known_dup'
REASON_PART = 'part'
REASON_BACKGROUND = 'background'
REASON_NOT_OBJECT = 'non_object'
REASON_OBJECT = 'object'
REASON_MIXED = 'mixed'
ALL_REASONS = [REASON_NOISE, REASON_DUP, REASON_KNOWN_DUP, REASON_PART,
               REASON_BACKGROUND, REASON_NOT_OBJECT, REASON_MIXED, REASON_OBJECT]


def assign_three(ks, us, bs, k_labels, u_labels, cfg, known_conf=None, obj_score=None):
    """三库竞争+相对裕度归属（替换 CSD 绝对阈值路由，训练缓冲与推理共用）。

    ks/us/bs: [N, C] 与 known/unknown/background 库的余弦相似度（库可为空 -> 0 列）。
    cfg: 读 ROUTER_MARGIN_KU / ROUTER_MARGIN_BG / ROUTER_FLOOR。
    返回 (cats, labels, scores)：
      cats   : 'known' | 'unknown' | 'bg' | 'amb'(低置信, 两侧都不压倒)
      labels : int(已知类码) / str('u0','u1'...) / None
      scores : 该归属用的相似度
    采用相对裕度进行归属决策，降低特征尺度变化对路由的影响。
    """
    floor = float(getattr(cfg, 'ROUTER_FLOOR', 0.2))
    k_floor = float(getattr(cfg, 'ROUTER_KNOWN_FLOOR', floor) or floor)
    m_ku = float(getattr(cfg, 'ROUTER_MARGIN_KU', 0.15))
    m_bg = float(getattr(cfg, 'ROUTER_MARGIN_BG', 0.15))
    u_bias = float(getattr(cfg, 'ROUTER_UNKNOWN_BIAS', 0.0))
    u_floor = float(getattr(cfg, 'ROUTER_UNKNOWN_FLOOR', floor))
    conf_pen = float(getattr(cfg, 'ROUTER_CONF_PENALTY', 0.0))
    novel_conf = float(getattr(cfg, 'ROUTER_NOVEL_CONF', 0.0))
    novel_obj = float(getattr(cfg, 'ROUTER_NOVEL_DET', 0.0))
    known_margin = float(getattr(cfg, 'ROUTER_KNOWN_MARGIN', 0.0))
    n = ks.size(0)
    dev = ks.device
    sk = ks.max(dim=1)[0] if ks.size(1) else torch.full((n,), -1.0, device=dev)
    if ks.size(1) > 1:
        _k2 = ks.topk(2, dim=1)[0]
        k_margin = _k2[:, 0] - _k2[:, 1]
    else:
        k_margin = torch.full((n,), 1.0, device=dev)
    su = us.max(dim=1)[0] if us.size(1) else torch.full((n,), -1.0, device=dev)
    sb = bs.max(dim=1)[0] if bs.size(1) else torch.full((n,), -1.0, device=dev)
    cats, labels, scores = [], [], []
    for i in range(n):
        a, b_, c = float(sk[i]), float(su[i]), float(sb[i])
        if known_conf is not None and conf_pen > 0:
            _cf = max(0.0, min(1.0, float(known_conf[i])))
            a_eff = a - conf_pen * (1.0 - _cf)
        else:
            a_eff = a
        _ob = float(obj_score[i]) if obj_score is not None else 1.0
        if (u_labels and known_conf is not None and novel_conf > 0
                and float(known_conf[i]) < novel_conf and _ob >= novel_obj):
            cats.append('unknown')
            labels.append(u_labels[int(us[i].argmax().item())])
            scores.append(max(b_, _ob)); continue
        if (c >= max(a_eff, b_) + m_bg and c >= floor):
            cats.append('bg'); labels.append(None); scores.append(c); continue
        if (u_labels and b_ >= u_floor
                and b_ + u_bias >= a_eff + m_ku):
            cats.append('unknown')
            labels.append(u_labels[int(us[i].argmax().item())])
            scores.append(max(b_, _ob) if obj_score is not None else b_); continue
        if (a_eff >= b_ + m_ku and a_eff >= k_floor and k_labels
                and float(k_margin[i]) >= known_margin):
            cats.append('known')
            labels.append(int(k_labels[int(ks[i].argmax().item())]))
            scores.append(a_eff); continue
        if (u_labels and b_ >= u_floor
                and float(k_margin[i]) < known_margin
                and b_ >= c + m_bg):
            cats.append('unknown')
            labels.append(u_labels[int(us[i].argmax().item())])
            scores.append(max(b_, _ob) if obj_score is not None else b_); continue
        cats.append('amb'); labels.append(None); scores.append(max(a_eff, b_, c))
    return cats, labels, scores


def _mask_iou(m1, m2, bbox1=None, bbox2=None):
    """掩码 IoU；给定 bbox 时只在外接框并集内计算，避免每对都扫全图。

    原实现对 600×600 全图做 logical_and/or；300 个候选时 NMS 是 O(N²) 全图扫描，
    单图会从秒级退化到几十秒。bbox 裁剪后只算有重叠的区域。
    """
    if bbox1 is not None and bbox2 is not None:
        x1 = int(min(bbox1[0], bbox2[0])); y1 = int(min(bbox1[1], bbox2[1]))
        x2 = int(max(bbox1[2], bbox2[2])); y2 = int(max(bbox1[3], bbox2[3]))
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(m1.shape[1], x2); y2 = min(m1.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        m1 = m1[y1:y2, x1:x2]
        m2 = m2[y1:y2, x1:x2]
    inter = np.logical_and(m1, m2).sum()
    u = np.logical_or(m1, m2).sum()
    return inter / max(int(u), 1)


def _mask_inside_gt_ratio(mask, gt_boxes):
    """掩码像素落在任一 GT 框内的占比（部位 vs 独立物）。"""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0.0
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    in_x = (xs[:, None] >= gt[None, :, 0]) & (xs[:, None] < gt[None, :, 2])
    in_y = (ys[:, None] >= gt[None, :, 1]) & (ys[:, None] < gt[None, :, 3])
    return float((in_x & in_y).any(axis=1).mean())


def _mask_inside_gt_mask_ratio(mask, gt_segs):
    """掩码像素落在任一 GT 精确掩码内的占比（部位 vs 独立物）。
    用GT精确掩码代替GT矩形框，避免误删GT框内的独立物体（小推车/铁架子）。
    """
    ys, xs = np.where(mask)
    if len(xs) == 0 or not gt_segs:
        return 0.0
    in_any = np.zeros(len(xs), dtype=bool)
    for gs in gt_segs:
        gs_bool = np.asarray(gs, dtype=bool)
        in_any |= gs_bool[ys, xs]
    return float(in_any.mean())


def _mask_containment(mask_a, mask_b):
    """mask_a 像素落在 mask_b 内的比例（0~1）：包含率。"""
    inter = np.logical_and(mask_a, mask_b).sum()
    return float(inter) / max(int(mask_a.sum()), 1)


def _mask_to_bbox(mask):
    """mask -> (x1, y1, x2, y2) 边界框（+1 保证非空）。"""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _box_iou(box, boxes):
    box = np.asarray(box, dtype=np.float64).reshape(-1, 4)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1 = np.maximum(box[:, 0:1], boxes[:, 0])
    y1 = np.maximum(box[:, 1:2], boxes[:, 1])
    x2 = np.minimum(box[:, 2:3], boxes[:, 2])
    y2 = np.minimum(box[:, 3:4], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_b = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    area_bs = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_b[:, None] + area_bs - inter
    return inter / np.maximum(union, 1e-6)


def mask_objectness(seg, grad_map, gray, H, W, cfg):
    """只用提案自身判断它是不是一个物体（不看 GT，不看任何原型库）。

    obj_score = w_e*log(mask 边界梯度均值) - w_a*log(mask 面积占比)
      物体有清晰闭合轮廓、面积适中 → 分高；背景块轮廓弱、面积大 → 分低。

    内部一致性（只用来否决"背景候选"，不碰已判前景的框）：
      std      : mask 内部灰度标准差（混杂两类内容时偏高）
      hi_frac  : mask 内部强梯度像素占比（内部含物体轮廓/条纹时偏高）
      strong_frac: 边界上强边(>80)像素占比（闭合轮廓高，草地/山坡纹理块低）
    返回 (obj_score, is_not_object, is_clean, hi_frac)；第 2 位为 True 表示判为非物体
    """
    import cv2
    seg_u8 = np.ascontiguousarray(seg.astype(np.uint8))
    m_area = float(seg_u8.sum())
    if m_area < 4:
        return 0.0, False, True, 0.0
    er = cv2.erode(seg_u8, np.ones((3, 3), np.uint8), iterations=1)
    bd = (seg_u8 - er).astype(bool)
    eg = float(grad_map[bd].mean()) if bd.any() else 0.0
    strong_frac = float((grad_map[bd] > 80.0).mean()) if bd.any() else 0.0
    ratio = m_area / float(H * W)
    w_e = float(getattr(cfg, 'BG_OBJ_EG_WEIGHT', 1.0))
    w_a = float(getattr(cfg, 'BG_OBJ_AREA_WEIGHT', 0.5))
    obj_score = w_e * float(np.log(max(eg, 1.0))) - w_a * float(np.log(max(ratio, 1e-4)))
    is_bg = (ratio >= float(getattr(cfg, 'BG_OBJ_MIN_RATIO', 0.01)) and
             obj_score < float(getattr(cfg, 'BG_OBJ_THRESH', 6.6)))

    if strong_frac < float(getattr(cfg, 'BG_OBJ_STRONG_MIN', 0.4)):
        is_bg = True

    ys, xs = np.where(seg)
    if len(xs):
        bw = float(xs.max() - xs.min() + 1)
        bh = float(ys.max() - ys.min() + 1)
        span = (bw >= float(getattr(cfg, 'BG_OBJ_SPAN_RATIO', 0.5)) * W or
                bh >= float(getattr(cfg, 'BG_OBJ_SPAN_RATIO', 0.5)) * H)
        ar = max(bw, bh) / max(1.0, min(bw, bh))
        if span and ar >= float(getattr(cfg, 'BG_OBJ_SPAN_AR', 6.0)):
            is_bg = True
        thin = min(bw, bh)
        if ar >= float(getattr(cfg, 'BG_OBJ_THIN_AR', 8.0)) and thin <= float(getattr(cfg, 'BG_OBJ_THIN_SIDE', 24.0)):
            is_bg = True

    er2 = cv2.erode(seg_u8, np.ones((5, 5), np.uint8), iterations=1)
    inner = er2.astype(bool)
    tau = float(getattr(cfg, 'BG_INNER_GRAD_TAU', 80.0))
    hi_frac = float((grad_map[inner] > tau).mean()) if inner.any() else 0.0
    std = float(gray[seg].std()) if gray is not None else 0.0
    is_clean = (std <= float(getattr(cfg, 'BG_INNER_STD_MAX', 55.0)) and
                hi_frac <= float(getattr(cfg, 'BG_INNER_HI_MAX', 0.10)))
    return obj_score, is_bg, is_clean, hi_frac


def filter_thin_strips(segs, H, W, cfg):
    """纯几何剔除 AMG 提议里的细长条背景块（草地/堤岸/地平线过渡带）。

    长条块特征（无需梯度，bbox 几何即可判）：
      ① 横/纵跨 >= 幅面一半 且 长宽比 >= AR_SPAN  —— 全幅细横/竖条（如地平线过渡带）
      ② 长宽比 >= AR_THIN 且 短边 <= THIN_SIDE      —— 极细长条
      ③ 长宽比 >= AR_FILL 且 填充率(面积/bbox) <= FILL —— 细长且不成形
    真实长形物（船、横躺的人）填充率高、或短边不小，不会被这三条命中。
    返回过滤后的 bool 掩码列表，输入输出元素均为 bool。
    """
    ar_span = float(getattr(cfg, 'AMG_STRIP_SPAN_AR', 6.0))
    span_ratio = float(getattr(cfg, 'AMG_STRIP_SPAN', 0.5))
    ar_thin = float(getattr(cfg, 'AMG_STRIP_THIN_AR', 8.0))
    thin_side = float(getattr(cfg, 'AMG_STRIP_THIN_SIDE', 24.0))
    ar_fill = float(getattr(cfg, 'AMG_STRIP_FILL_AR', 6.0))
    fill_max = float(getattr(cfg, 'AMG_STRIP_FILL', 0.4))
    out = []
    for s in segs:
        m = np.asarray(s, dtype=bool)
        ys, xs = np.where(m)
        if len(xs) == 0:
            continue
        bw = float(xs.max() - xs.min() + 1)
        bh = float(ys.max() - ys.min() + 1)
        area = float(m.sum())
        ar = max(bw, bh) / max(1.0, min(bw, bh))
        fill = area / max(1.0, bw * bh)
        spans = (bw >= span_ratio * W) or (bh >= span_ratio * H)
        thin = min(bw, bh)
        if (spans and ar >= ar_span) or (ar >= ar_thin and thin <= thin_side) \
                or (ar >= ar_fill and fill <= fill_max):
            continue
        out.append(m)
    return out


def filter_large_bg(segs, H, W, cfg):
    """纯几何剔除整幅大背景 mask（天空/地面/水面/柏油路）。

    背景 = 区域块，横贯整幅画面：其 bbox 触及对边（左右都贴到 或 上下都贴到），
    或触及 >= MIN_EDGE 条图像边缘。真实大物体常只贴一条边（画面右缘的大车、
    底部的小船），不应被"单边抵边"误删，故不再用"单边+跨度"判据。
    判据（占比大 且 (触对边 或 抵边>=MIN_EDGE)）→ 判为大背景，剔除。
    返回过滤后的 bool 掩码列表。
    """
    area_ratio = float(getattr(cfg, 'AMG_LARGE_AREA_RATIO', 0.25))
    min_edges = int(getattr(cfg, 'AMG_LARGE_MIN_EDGE', 3))
    out = []
    for s in segs:
        m = np.asarray(s, dtype=bool)
        ys, xs = np.where(m)
        if len(xs) == 0:
            continue
        area = float(m.sum())
        t = (xs.min() <= 2, xs.max() >= W - 3,
             ys.min() <= 2, ys.max() >= H - 3)
        touches = sum(t)
        opposite = (t[0] and t[1]) or (t[2] and t[3])
        big = area >= area_ratio * H * W
        if big and (opposite or touches >= min_edges):
            continue
        out.append(m)
    return out


def filter_sem_bg(segs, H, W, cfg, feat_fn, lib, grad_map=None, gray=None):
    """语义背景抑制：离原型库很远(>AMG_SEM_BG_T)且物体性判为背景的掩码剔除。

    用框架自身的原型库判据 dist_to_lib = 1 - (lib @ norm(feat)).max()，[0,2]。
    非物体区域的 DINOv2 池化特征通常远离所有已知类原型，真实物体则更接近原型。

    **物体性门控（关键）：** dist_to_lib 无法区分"未知物体"与"背景"——两者都
    远离已知类原型。000014 广告牌上的人，其整块招牌掩码的特征远离 person 原型，
    若不设门控会被误删。故仅当 离库远 **且** mask_objectness 判其为非物体(is_bg)
    时才剔除；离库远但像物体的掩码（未知对象/上招牌的人）一律保留。
    若不传 grad_map/gray（无法判物体性），则退化为纯距离判据（保守：保留之）。
    返回 (过滤后的掩码列表, 剔除数)。
    """
    t = float(getattr(cfg, 'AMG_SEM_BG_T', 0.45))
    if lib is None or lib.shape[0] == 0:
        return [np.asarray(s, dtype=bool) for s in segs], 0
    out = []
    n = 0
    for s in segs:
        m = np.asarray(s, dtype=bool)
        v = feat_fn(m)
        v = np.asarray(v, np.float32)
        v = v / (np.linalg.norm(v) + 1e-8)
        d = float(1.0 - (lib @ v).max())
        if d > t:
            if grad_map is not None and gray is not None:
                _o, _is_bg, _clean, _hi = mask_objectness(m, grad_map, gray, H, W, cfg)
                if not _is_bg:
                    out.append(m)
                    continue
            else:
                out.append(m)
                continue
            n += 1
            continue
        out.append(m)
    return out, n


def fragment_merge(segs, H, W, cfg):
    """无 score 版碎片合并：把被拆碎的同物体小掩码(如鸟脚)并回整体。

    viz 的 AMG 池是纯 bool 掩码，不含 AMG 的 predicted_iou/stability_score，
    所以这里不按 score 让步，只用几何包含关系：
      小掩码 j 若 面积 < FRAG_REL_AREA × 某更大掩码 i 的面积，
      且 j 的像素有 >= FRAG_CONTAIN 落在 i 内 → 视为 i 的部件，并入(取并集)。
    迭代至稳定(最多 AMG_FRAG_MAX_ITER)。返回 (合并后的掩码列表, 合并数)。
    """
    rel = float(getattr(cfg, 'AMG_FRAG_REL_AREA', 0.25))
    cont = float(getattr(cfg, 'AMG_FRAG_CONTAIN', 0.5))
    max_iter = int(getattr(cfg, 'AMG_FRAG_MAX_ITER', 2))
    masks = [np.asarray(s, dtype=bool) for s in segs if np.asarray(s, dtype=bool).sum() > 0]
    count = 0
    for _ in range(max_iter):
        order = sorted(range(len(masks)), key=lambda i: -int(masks[i].sum()))
        absorb = {}
        for i in order:
            cur = masks[i]
            cur_a = int(cur.sum())
            if cur_a <= 0:
                continue
            for j in order:
                if j == i or j in absorb:
                    continue
                j_a = int(masks[j].sum())
                if j_a <= 0 or j_a >= rel * cur_a:
                    continue
                if _mask_containment(masks[j], cur) >= cont:
                    absorb[j] = i
        if not absorb:
            break
        merged = {}
        for j, i in absorb.items():
            merged.setdefault(i, []).append(j)
        new = []
        for i in range(len(masks)):
            if i in absorb:
                continue
            m = masks[i]
            for j in merged.get(i, []):
                m = np.logical_or(m, masks[j])
                count += 1
            new.append(m)
        masks = new
    return masks, count


def filter_small_noise(segs, H, W, cfg):
    """剔除 AMG 池中的细小噪声掩码，但保留真实的小型远处物体。

    小掩码不一定是噪声：水面上的细小远处物体也可能是真实未知对象，
    不能仅按面积删除。以下两类视为噪声:
      ① 冗余子掩码 : m 面积 < REDUNDANT_RATIO×某更大掩码 L，且 m 像素有
                      >= REDUNDANT_COVER 落在 L 内 → 同物体的多粒度重复（保留 L）。
      ② 边缘细条   : m 触及图像边缘且其较窄一维 <= EDGE_SLIVER → 被画幅裁切的
                      细条伪影（真实物体不会是 5px 宽的细条）。
    孤立小掩码（不冗余、不贴边）一律保留——它们可能是远处的真实小物体。
    返回 (过滤后的掩码列表, 剔除数)。
    """
    redundant_cover = float(getattr(cfg, 'AMG_SMALL_REDUNDANT_COVER', 0.9))
    redundant_ratio = float(getattr(cfg, 'AMG_SMALL_REDUNDANT_RATIO', 0.6))
    edge_sliver = int(getattr(cfg, 'AMG_SMALL_EDGE_SLIVER', 5))
    masks = [np.asarray(s, dtype=bool) for s in segs if np.asarray(s, dtype=bool).sum() > 0]
    if len(masks) < 2:
        return masks, 0
    order = sorted(range(len(masks)), key=lambda i: -int(masks[i].sum()))
    areas = [int(m.sum()) for m in masks]
    out = []
    n = 0
    for i in range(len(masks)):
        m = masks[i]
        a = areas[i]
        ys, xs = np.where(m)
        touch = (xs.min() <= 2 or xs.max() >= W - 3
                 or ys.min() <= 2 or ys.max() >= H - 3)
        bw = float(xs.max() - xs.min() + 1)
        bh = float(ys.max() - ys.min() + 1)
        if touch and min(bw, bh) <= edge_sliver:
            n += 1
            continue
        drop = False
        for k in order:
            if areas[k] <= a:
                continue
            if a < redundant_ratio * areas[k] \
                    and _mask_containment(m, masks[k]) >= redundant_cover:
                drop = True
                break
        if drop:
            n += 1
            continue
        out.append(m)
    return out, n


def _boundary(seg):
    import cv2
    u8 = np.ascontiguousarray(seg.astype(np.uint8))
    er = cv2.erode(u8, np.ones((3, 3), np.uint8), iterations=1)
    return (u8 - er).astype(bool)


def _hist_sim(a, b, bins=32):
    """灰度直方图交集相似度，衡量两块是否同一种材质。"""
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size < 8 or b.size < 8:
        return 0.0
    ha, _ = np.histogram(a, bins=bins, range=(0.0, 255.0))
    hb, _ = np.histogram(b, bins=bins, range=(0.0, 255.0))
    ha = ha / max(1.0, ha.sum())
    hb = hb / max(1.0, hb.sum())
    return float(np.minimum(ha, hb).sum())


def _whole_ok(seg, grad_map, gray, H, W, cfg):
    """吞并者资格：它自己必须是一个干净的单体，不能是混杂块（草地+斑马群没有资格）。"""
    if grad_map is None:
        return True
    _o, _non, _clean, _hi = mask_objectness(seg, grad_map, gray, H, W, cfg)
    return (not _non) and _clean


def _containment_prune(items, cfg, grad_map=None, gray=None, H=0, W=0):
    """整体性过滤：把"局部"并入"整体"，四条同时满足才吞。

    局部（腿/头/窗格/车身部件）与遮挡在前面的独立物体的区别：
        局部     : 被整体覆盖 >=0.85、自身几乎无自由边界、与整体同材质
        遮挡物体 : 有可见部分露在外面（覆盖低）、可见段带自由边界、材质不同
    任一条件不满足一律保留——宁可留一个局部框，也不误删一个真实物体。
    """
    cov_thr = float(getattr(cfg, 'BG_CONTAIN_THR', 0.85))
    area_ratio = float(getattr(cfg, 'BG_CONTAIN_AREA', 1.3))
    free_max = float(getattr(cfg, 'BG_CONTAIN_FREE_MAX', 0.15))
    sim_min = float(getattr(cfg, 'BG_CONTAIN_SIM_MIN', 0.7))
    order = sorted(items, key=lambda k: -float(np.asarray(k['seg'], dtype=bool).sum()))
    out = []
    n_drop = 0
    for k in order:
        s = np.asarray(k['seg'], dtype=bool)
        a = float(s.sum())
        if a <= 0:
            continue
        bd = _boundary(s)
        nbd = max(1.0, float(bd.sum()))
        drop = False
        for o in out:
            so = np.asarray(o['seg'], dtype=bool)
            ao = float(so.sum())
            if ao < area_ratio * a:
                continue
            cov = float((s & so).sum()) / a
            if cov < cov_thr:
                continue
            free = float((bd & ~so).sum()) / nbd
            if free > free_max:
                continue
            if gray is not None:
                if _hist_sim(gray[s], gray[so]) < sim_min:
                    continue
            if not _whole_ok(so, grad_map, gray, H, W, cfg):
                continue
            drop = True
            break
        if drop:
            n_drop += 1
        else:
            out.append(k)
    return out, n_drop


def filter_proposals(amasks, H, W, cfg, gt_boxes=None, gt_segs=None,
                     grad_map=None, gray=None, collect=None):
    """提议过滤：NMS -> 整体性剪枝 -> 提纯 -> GT 认领，训练与推理共用同一条判据。

    阶段 1  NMS 0.60：在完整提议集上去重，产出的量级就是基础集合的上限
    阶段 2  整体性剪枝：局部并入整体（四条件，见 _containment_prune）
    阶段 3  提纯：非物体（平滑大块/纹理块/细条）剔出基础集合
    阶段 4  GT 认领：前景里分已知 / 未知

    Args:
        grad_map: [H,W] float 灰度梯度幅值图，提供时才做物体性判别
        gray:     [H,W] float 灰度图，用于内部一致性与材质相似度
    """
    counts = {r: 0 for r in ALL_REASONS}

    def _rec(lst, tag, x, y, x2, y2, seg, score):
        if collect is not None:
            lst.append({'box': [x, y, x2, y2], 'seg': seg,
                        'score': score, 'tag': tag})

    iou_thr = float(getattr(cfg, 'SAM2_UNKNOWN_IOU_THRESH', 0.9))
    min_area = int(getattr(cfg, 'SAM2_UNKNOWN_MIN_AREA', 400))
    max_ratio = float(getattr(cfg, 'SAM2_UNKNOWN_MAX_AREA_RATIO', 0.95))
    nms_thr = float(getattr(cfg, 'PROPOSAL_NMS_THRESH', 0.7))
    obj_thr = float(getattr(cfg, 'GT_IOU_MATCH_THRESH', 0.5))
    bg_min_ratio = float(getattr(cfg, 'BG_SAMPLE_MIN_AREA_RATIO', 0.15))

    items = sorted(amasks, key=lambda m: -float(m['predicted_iou']))
    cands = []
    for m in items:
        x, y, w, h = (int(v) for v in m['bbox'])
        x = max(0, x); y = max(0, y)
        x2 = min(W, x + w); y2 = min(H, y + h)
        area = (x2 - x) * (y2 - y)
        score = float(m['predicted_iou'])
        seg = np.asarray(m['segmentation'], dtype=bool)
        _area_ratio = area / float(H * W)
        big_block = _area_ratio >= bg_min_ratio
        is_independent = False
        if gt_segs and gt_boxes is not None and len(gt_boxes):
            inside_pre = _mask_inside_gt_mask_ratio(seg, gt_segs)
            is_independent = inside_pre < 0.01
        effective_iou_thr = iou_thr
        if effective_iou_thr > 0 and score < effective_iou_thr and not big_block:
            _rec(collect, REASON_NOISE, x, y, x2, y2, seg, score)
            counts[REASON_NOISE] += 1; continue
        if min_area > 0 and area < min_area:
            _rec(collect, REASON_NOISE, x, y, x2, y2, seg, score)
            counts[REASON_NOISE] += 1; continue
        if max_ratio > 0 and area > max_ratio * H * W:
            _rec(collect, REASON_NOISE, x, y, x2, y2, seg, score)
            counts[REASON_NOISE] += 1; continue
        _bc = np.array([x, y, x2, y2], dtype=np.float64)
        _ac = max(1.0, (x2 - x) * (y2 - y))
        _dup = False
        for k in cands:
            _bk = np.asarray(k['box'], dtype=np.float64)
            _iw = max(0.0, min(_bc[2], _bk[2]) - max(_bc[0], _bk[0]))
            _ih = max(0.0, min(_bc[3], _bk[3]) - max(_bc[1], _bk[1]))
            _inter = _iw * _ih
            _ak = max(1.0, (_bk[2] - _bk[0]) * (_bk[3] - _bk[1]))
            if _inter < 0.4 * min(_ac, _ak):
                continue
            if _mask_iou(seg, k['seg'], _bc, _bk) >= nms_thr:
                _dup = True; break
        if _dup:
            _rec(collect, REASON_DUP, x, y, x2, y2, seg, score)
            counts[REASON_DUP] += 1; continue
        cands.append({'box': [x, y, x2, y2], 'seg': seg, 'score': score,
                      'area_ratio': _area_ratio, 'big_block': big_block,
                      'is_independent': is_independent})

    cands, n_contain = _containment_prune(cands, cfg, grad_map, gray, H, W)
    counts[REASON_PART] += n_contain

    kept = []
    for k in cands:
        x, y, x2, y2 = k['box']
        seg = k['seg']
        score = k['score']
        area = (x2 - x) * (y2 - y)
        _area_ratio = float(k['area_ratio'])
        big_block = bool(k['big_block'])
        is_independent = bool(k['is_independent'])

        tag = REASON_OBJECT
        if grad_map is not None:
            _s, _non, _clean, _hi = mask_objectness(seg, grad_map, gray, H, W, cfg)
            if _non and not big_block:
                tag = REASON_NOT_OBJECT

        if tag == REASON_NOT_OBJECT and gt_boxes is not None and len(gt_boxes):
            _gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
            if gt_segs:
                _inside = _mask_inside_gt_mask_ratio(seg, gt_segs)
            else:
                _inside = _mask_inside_gt_ratio(seg, _gt)
            if _inside >= 0.5:
                tag = REASON_OBJECT

        if tag == REASON_MIXED:
            _rec(collect, REASON_MIXED, x, y, x2, y2, seg, score)
            counts[REASON_MIXED] += 1; continue
        if tag == REASON_NOT_OBJECT:
            _rec(collect, REASON_NOT_OBJECT, x, y, x2, y2, seg, score)
            counts[REASON_NOT_OBJECT] += 1
            continue

        if tag == REASON_OBJECT and gt_boxes is not None and len(gt_boxes):
            gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
            ious = _box_iou(np.array([x, y, x2, y2], dtype=np.float64), gt)
            max_iou = float(ious.max().item()) if ious.size else 0.0
            if max_iou >= obj_thr and not is_independent:
                _rec(collect, REASON_KNOWN_DUP, x, y, x2, y2, seg, score)
                counts[REASON_KNOWN_DUP] += 1; continue

        _rec(collect, tag, x, y, x2, y2, seg, score)
        kept.append({'box': [x, y, x2, y2], 'seg': seg, 'score': score, 'tag': tag})
        counts[tag] += 1
    return kept, counts


def smart_merge_masks(amasks, H, W, cfg):
    """把被 AMG 拆碎的同物体小掩码并回整体。输入/输出均为 AMG dict 列表。

    规则（迭代至稳定，最多 MAX_ITERATIONS 次）：
      规则1：小掩码(面积 < SMALL_AREA_RATIO×H×W) 且 >CONTAINMENT_THRESH 像素落在另一大掩码内
             → 并入该大掩码（取并集）；
      规则2：两掩码掩码IoU > MASK_IOU_THRESH → 合并（取并集）。
    返回 (merged_mask_dicts, merge_count)。dict 含 segmentation/bbox(xywh)/predicted_iou/
    stability_score/area，与 filter_proposals 输入格式一致。
    """
    small_ratio = float(getattr(cfg, 'SAM2_MERGE_SMALL_AREA_RATIO', 0.05))
    rel_area_enable = bool(getattr(cfg, 'SAM2_MERGE_RELAREA_ENABLE', True))
    rel_area_ratio = float(getattr(cfg, 'SAM2_MERGE_AREA_RATIO', 0.4))
    score_slack = float(getattr(cfg, 'SAM2_MERGE_SCORE_SLACK', 0.02))
    debug_path = getattr(cfg, 'SAM2_MERGE_DEBUG_OUT', '')
    debug_list = [] if debug_path else None
    cont_thresh = float(getattr(cfg, 'SAM2_MERGE_CONTAINMENT_THRESH', 0.7))
    mask_iou_thresh = float(getattr(cfg, 'SAM2_MERGE_MASK_IOU_THRESH', 0.3))
    max_iter = int(getattr(cfg, 'SAM2_MERGE_MAX_ITERATIONS', 3))
    min_area = int(getattr(cfg, 'SAM2_MERGE_MIN_AREA', 100))

    masks = [(np.asarray(m['segmentation'], dtype=bool), float(m.get('predicted_iou', 0)),
              float(m.get('stability_score', 0)))
             for m in amasks if np.asarray(m['segmentation'], dtype=bool).sum() > 0]
    merge_count = 0
    for _ in range(max_iter):
        n = len(masks)
        if n < 2:
            break
        order = sorted(range(n), key=lambda i: -masks[i][0].sum())
        absorbed = set()
        merged = []
        for i in order:
            if i in absorbed:
                continue
            cur_seg, cur_sc, cur_st = masks[i]
            cur_area = int(cur_seg.sum())
            for j in order:
                if j in absorbed or j == i:
                    continue
                j_seg, j_sc, j_st = masks[j]
                j_area = int(j_seg.sum())
                if _mask_iou(cur_seg, j_seg) > mask_iou_thresh:
                    cur_seg = np.logical_or(cur_seg, j_seg)
                    cur_sc, cur_st = max(cur_sc, j_sc), max(cur_st, j_st)
                    cur_area = int(cur_seg.sum())
                    absorbed.add(j)
                    merge_count += 1
                    continue
                is_small_abs = (j_area < small_ratio * H * W and j_area >= min_area)
                is_small_rel = (rel_area_enable and j_area >= min_area
                                and j_area / max(cur_area, 1) < rel_area_ratio)
                if is_small_abs or is_small_rel:
                    cont = _mask_containment(j_seg, cur_seg)
                    if cont >= cont_thresh:
                        if debug_list is not None:
                            debug_list.append({
                                'ratio': round(j_area / max(cur_area, 1), 4),
                                'dscore': round(j_sc - cur_sc, 4),
                                'area': int(j_area),
                                'merged': bool(cur_sc + score_slack >= j_sc),
                            })
                    if (cont >= cont_thresh
                            and cur_sc + score_slack >= j_sc):
                        cur_seg = np.logical_or(cur_seg, j_seg)
                        cur_sc, cur_st = max(cur_sc, j_sc), max(cur_st, j_st)
                        cur_area = int(cur_seg.sum())
                        absorbed.add(j)
                        merge_count += 1
            _ = cur_area
            merged.append((cur_seg, cur_sc, cur_st))
        masks = merged
        if len(absorbed) == 0:
            break

    out = []
    for seg, sc, st in masks:
        x1, y1, x2, y2 = _mask_to_bbox(seg)
        out.append({
            'segmentation': seg,
            'area': int(seg.sum()),
            'predicted_iou': sc,
            'stability_score': st,
            'bbox': [x1, y1, x2 - x1, y2 - y1],
        })
    if debug_list is not None:
        try:
            import json as _json
            with open(debug_path, 'a', encoding='utf-8') as _f:
                _f.write(_json.dumps(debug_list, ensure_ascii=False) + '\n')
        except Exception:
            pass
    return out, merge_count


def _lab_of(img_rgb):
    """uint8 RGB(H,W,3) -> Lab float3(H,W)（颜色连续性判据用）。"""
    import cv2
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)


def _local_maxima(dt, min_dist, topk=8):
    """距离变换上的局部极大峰：按 dt 降序贪心选峰，峰间距离>=min_dist。"""
    h, w = dt.shape
    ys, xs = np.where(dt > 0)
    peaks = []
    if len(xs) == 0:
        return peaks
    order = np.argsort(-dt[ys, xs])
    for k in order:
        y, x = int(ys[k]), int(xs[k])
        ok = True
        for (py, px) in peaks:
            if (y - py) ** 2 + (x - px) ** 2 < min_dist * min_dist:
                ok = False
                break
        if ok:
            peaks.append((y, x))
            if len(peaks) >= topk:
                break
    return peaks


def split_saddles(segments, H, W, cfg, img_lab=None, feat_vecs=None):
    """拆分阶段：一个连通掩码内若藏多个峰，沿'细腰'切开（§2.2 / 规格 5.1）。

    对每个掩码做距离变换，取显著峰；若存在两个主峰且中间鞍点足够深、
    峰幅度比不过陡，则把掩码按"各像素距最近峰"的测地归属切成两半。
    返回 (list[bool掩码], n_split)。输入的 segments 是 bool 二值掩码列表。
    """
    import cv2
    saddle_depth = float(getattr(cfg, 'SPLIT_SADDLE_DEPTH', 0.35))
    dist_rel = float(getattr(cfg, 'SPLIT_DIST_REL', 0.5))
    amp_rel = float(getattr(cfg, 'SPLIT_AMP_REL', 0.5))
    min_ratio = float(getattr(cfg, 'SPLIT_MIN_RATIO', 0.18))
    amin_area = float(getattr(cfg, 'SPLIT_MIN_AREA_RATIO', 0.005))

    out = []
    n_split = 0
    for seg in segments:
        m = np.asarray(seg, dtype=bool)
        a = int(m.sum())
        if a < 4 or a < amin_area * H * W:
            out.append(m)
            continue
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        peaks = _local_maxima(dt, min_dist=4)
        if len(peaks) < 2:
            out.append(m)
            continue
        pv = sorted(peaks, key=lambda p: -dt[p[0], p[1]])[:2]
        (y1, x1), (y2, x2) = pv[0], pv[1]
        amp1, amp2 = float(dt[y1, x1]), float(dt[y2, x2])
        if amp1 <= 0 or amp2 <= 0:
            out.append(m)
            continue
        if min(amp1, amp2) / max(amp1, amp2) < amp_rel:
            out.append(m)
            continue
        lab = np.zeros(m.shape, dtype=np.int8)
        from collections import deque
        dq = deque()
        lab[y1, x1] = 1; dq.append((y1, x1, 1))
        lab[y2, x2] = 2; dq.append((y2, x2, 2))
        while dq:
            y, x, c = dq.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < m.shape[0] and 0 <= nx < m.shape[1] \
                        and m[ny, nx] and lab[ny, nx] == 0:
                    lab[ny, nx] = c
                    dq.append((ny, nx, c))
        A = (lab == 1) & m
        B = (lab == 2) & m
        aA, aB = int(A.sum()), int(B.sum())
        if aA == 0 or aB == 0:
            out.append(m)
            continue
        if min(aA, aB) < min_ratio * a:
            out.append(m)
            continue
        saddle_max_dt = float(dt[m].max())
        peak_mean = 0.5 * (amp1 + amp2)
        if peak_mean < saddle_depth * saddle_max_dt:
            out.append(m)
            continue
        out.append(A)
        out.append(B)
        n_split += 1
    return out, n_split


def _gap_between(bboxA, bboxB):
    """两外接框之间的间隙（水平/垂直最小分开距离）；不是零表示有间隔。"""
    ax1, ay1, ax2, ay2 = bboxA
    bx1, by1, bx2, by2 = bboxB
    gx = max(0, bx1 - ax2, ax1 - bx2)
    gy = max(0, by1 - ay2, ay1 - by2)
    return float(max(gx, gy))


def occlusion_merge(segments, H, W, cfg, img_lab=None, feat_vecs=None):
    """遮挡合并阶段：两块被遮挡切断的同物体区域补合成一个整体（§2.3 / 规格 5.1）。

    判据（全过才合并，与归并同款硬与）：
      面积比 <= OCC_RATIO；颜色Lab差 <= OCC_DLAB；语义余弦 >= OCC_COS；
      间隙 <= max(OCC_GAP_REL*等效直径, OCC_GAP_ABS)；合并后填充率 >= OCC_FILL。
    segments: list[(bool掩码, feat_vec)]，feat_vec 用于语义余弦（可为 None 则跳过余弦）。
    返回 (list[bool掩码], n_occ)。
    """
    ratio_max = float(getattr(cfg, 'OCC_RATIO', 4.0))
    dlab = float(getattr(cfg, 'OCC_DLAB', 14.0))
    cos_min = float(getattr(cfg, 'OCC_COS', 0.88))
    gap_rel = float(getattr(cfg, 'OCC_GAP_REL', 2.0))
    gap_abs = float(getattr(cfg, 'OCC_GAP_ABS', 30.0))
    fill_min = float(getattr(cfg, 'OCC_FILL', 0.55))
    min_area = float(getattr(cfg, 'OCC_MIN_AREA', 0.003))

    segs = list(segments)
    n_occ = 0
    changed = True
    while changed:
        changed = False
        n = len(segs)
        if n < 2:
            break
        merged_flag = [False] * n
        best = None
        for i in range(n):
            if merged_flag[i]:
                continue
            for j in range(i + 1, n):
                if merged_flag[j]:
                    continue
                si, sj = segs[i][0], segs[j][0]
                ai, aj = int(si.sum()), int(sj.sum())
                if ai < min_area * H * W or aj < min_area * H * W:
                    continue
                if max(ai, aj) / max(1, min(ai, aj)) > ratio_max:
                    continue
                bi, bj = _mask_to_bbox(si), _mask_to_bbox(sj)
                gap = _gap_between(bi, bj)
                if gap > 0:
                    diag_i = max(1.0, np.hypot(bi[2] - bi[0], bi[3] - bi[1]))
                    if gap > max(gap_rel * diag_i, gap_abs):
                        continue
                if feat_vecs is not None and len(feat_vecs) == n:
                    fi, fj = feat_vecs[i], feat_vecs[j]
                    if fi is not None and fj is not None:
                        cos = float(np.dot(fi, fj) / (np.linalg.norm(fi) * np.linalg.norm(fj) + 1e-8))
                        if cos < cos_min:
                            continue
                if img_lab is not None:
                    li = img_lab[si].mean(0)
                    lj = img_lab[sj].mean(0)
                    if float(np.linalg.norm(li - lj)) > dlab:
                        continue
                uni = np.logical_or(si, sj)
                uy, ux = np.where(uni)
                if len(ux) == 0:
                    continue
                fill = int(uni.sum()) / max(1, (ux.max() - ux.min() + 1) * (uy.max() - uy.min() + 1))
                if fill < fill_min:
                    continue
                score = ai + aj
                if best is None or score > best[0]:
                    best = (score, i, j)
        if best is not None:
            _s, i, j = best
            si, sj = segs[i][0], segs[j][0]
            uni = np.logical_or(si, sj)
            fi = feat_vecs[i] if feat_vecs is not None and len(feat_vecs) >= n else None
            segs[i] = (uni, fi)
            del segs[j]
            n_occ += 1
            changed = True
    return [s[0] for s in segs], n_occ


def improved_mask_postprocessing(amasks, H, W, cfg):
    """AMG 原始掩码 → 智能合并小掩码 → 过滤背景掩码（总入口）。

    Returns:
        object_masks: 处理后的 AMG dict 列表（供 filter_proposals 继续过滤）
        stats: dict(merge_count, bg_count, original_count, merged_count, final_count)
    """
    merged, merge_count = smart_merge_masks(amasks, H, W, cfg)
    stats = {
        'merge_count': merge_count,
        'bg_count': 0,
        'original_count': len(amasks),
        'merged_count': len(merged),
        'final_count': len(merged),
    }
    return merged, stats
