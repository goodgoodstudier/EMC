"""Main model for EMC: open-world incremental learning with SAM2 and DINOv2.

Pipeline: SAM2 proposal generation -> crop encoding with a frozen DINOv2
backbone -> three-channel routing (known/unknown/background) -> prototype
learning and SACD-based unknown clustering -> prototype libraries.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import config
from sam2_dinov2_memo.backbone import DINOv2ViTBackbone
from sam2_dinov2_memo.isl_loss import ISLLoss
from sam2_dinov2_memo.proposal import (assign_three, mask_objectness, _box_iou)
from sam2_dinov2_memo.prototype_lib import PrototypeLibrary
from sam2_dinov2_memo.decoupled_proto import GMMPrototypeLibrary
from sam2_dinov2_memo.objectness import ObjectnessHead, objectness_loss, obj_label_from_iou

logger = logging.getLogger('MEMO')


def _resolve_sam2_config_name(candidates):
    """选择可被 hydra 解析出 'model' 项的 SAM2 配置名。"""
    try:
        import sam2
        from hydra import compose
    except Exception:
        return candidates[0]
    tried = []
    for name in candidates:
        try:
            cfg = compose(config_name=name)
            if 'model' in cfg:
                return name
            tried.append(f'{name}(no-model)')
        except Exception as _e:
            tried.append(f'{name}({type(_e).__name__})')
    logger.warning(f"[SAM2] 配置名解析失败 {tried}，回退默认 {candidates[0]}")
    return candidates[0]


def _seg_to_rle(seg: np.ndarray) -> dict:
    """-> 可序列化 RLE dict（缓存存储用，压缩率高）。float/bool 掩码均兼容。"""
    from sam2.utils.amg import mask_to_rle_pytorch
    seg_b = np.asarray(seg, dtype=bool)
    t = torch.from_numpy(np.ascontiguousarray(seg_b.astype(np.uint8)))
    return mask_to_rle_pytorch(t.unsqueeze(0))[0]


def _rle_to_seg(rle: dict) -> np.ndarray:
    """RLE dict -> bool[H,W]。"""
    from sam2.utils.amg import rle_to_mask
    return np.asarray(rle_to_mask(rle), dtype=bool)


_IMAGENET_MEAN_U8 = np.array([124, 116, 104], dtype=np.uint8)


class _SAM2Backend:
    """惰性构建 SAM2（模型 + 框提示 predictor + 自动掩码生成器），保持一次加载、多处使用。"""

    _instance = None

    def __init__(self, cfg):
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        basename = cfg.SAM2_CONFIG.split('/')[-1]
        name = _resolve_sam2_config_name([
            cfg.SAM2_CONFIG,
            f'configs/sam2/{basename}',
            basename,
        ])
        self.model = build_sam2(
            name, ckpt_path=cfg.SAM2_CKPT_PATH, device=cfg.DEVICE,
            apply_postprocessing=True,
        )
        self.model.train(False)
        self.predictor = SAM2ImagePredictor(self.model)
        if bool(getattr(cfg, 'SAM2_USE_SUPERPIXEL_PROMPTS', False)):
            class SuperpixelSAM2AMG(SAM2AutomaticMaskGenerator):
                @torch.no_grad()
                def generate(self, image):
                    h, w = image.shape[:2]
                    grid = None
                    try:
                        import cv2
                        seeds = cv2.ximgproc.createSuperpixelSEEDS(
                            w, h, image.shape[2],
                            int(getattr(self, '_sp_num', 600)),
                            int(getattr(self, '_sp_levels', 4)),
                            int(getattr(self, '_sp_prior', 2)),
                            int(getattr(self, '_sp_hist_bins', 5)),
                        )
                        seeds.iterate(image, int(getattr(self, '_sp_iter', 5)))
                        labels = seeds.getLabels()
                        pts = []
                        for lab in np.unique(labels):
                            ys, xs = np.where(labels == lab)
                            if len(xs):
                                pts.append((int(np.median(xs)), int(np.median(ys))))
                        grid = np.asarray(pts, dtype=np.float32) / np.asarray([w, h], dtype=np.float32)
                        if grid.size == 0:
                            raise RuntimeError('empty superpixel grid')
                    except Exception:
                        grid = None
                    if getattr(self, '_sp_union', False):
                        base = np.asarray(
                            __import__('sam2.utils.amg', fromlist=['build_point_grid'])
                            .build_point_grid(int(getattr(self, '_sp_fallback_pps', 16))),
                            dtype=np.float32)
                        grid = base if grid is None else np.concatenate([base, grid], axis=0)
                    elif grid is None:
                        grid = np.asarray(
                            __import__('sam2.utils.amg', fromlist=['build_point_grid'])
                            .build_point_grid(int(getattr(self, '_sp_fallback_pps', 16))),
                            dtype=np.float32)
                    n_layers = int(getattr(self, 'crop_n_layers', 0)) + 1
                    self.point_grids = [grid] * n_layers
                    return super().generate(image)

            self.mask_generator = SuperpixelSAM2AMG(
                self.model,
                points_per_side=None,
                point_grids=[np.zeros((1, 2), dtype=np.float32)],
                pred_iou_thresh=cfg.SAM2_IOU_THRESH,
                stability_score_thresh=cfg.SAM2_STABILITY_THRESH,
                crop_n_layers=cfg.SAM2_CROP_N_LAYERS,
                min_mask_region_area=getattr(cfg, 'SAM2_MIN_MASK_AREA', 0),
                multimask_output=False,
                output_mode='binary_mask',
                points_per_batch=int(getattr(cfg, 'SAM2_POINTS_PER_BATCH', 64)),
            )
            self.mask_generator._sp_num = int(getattr(cfg, 'SAM2_SUPERPIXEL_NUM', 600))
            self.mask_generator._sp_iter = int(getattr(cfg, 'SAM2_SUPERPIXEL_ITER', 5))
            self.mask_generator._sp_prior = int(getattr(cfg, 'SAM2_SUPERPIXEL_PRIOR', 2))
            self.mask_generator._sp_levels = int(getattr(cfg, 'SAM2_SUPERPIXEL_LEVELS', 4))
            self.mask_generator._sp_hist_bins = int(getattr(cfg, 'SAM2_SUPERPIXEL_HIST_BINS', 5))
            self.mask_generator._sp_fallback_pps = int(getattr(cfg, 'SAM2_POINTS_PER_SIDE', 16))
            self.mask_generator._sp_union = bool(getattr(cfg, 'SAM2_PROMPT_UNION', False))
        else:
            self.mask_generator = SAM2AutomaticMaskGenerator(
                self.model,
                points_per_side=cfg.SAM2_POINTS_PER_SIDE,
                pred_iou_thresh=cfg.SAM2_IOU_THRESH,
                stability_score_thresh=cfg.SAM2_STABILITY_THRESH,
                crop_n_layers=cfg.SAM2_CROP_N_LAYERS,
                min_mask_region_area=getattr(cfg, 'SAM2_MIN_MASK_AREA', 0),
                multimask_output=False,
                output_mode='binary_mask',
                points_per_batch=int(getattr(cfg, 'SAM2_POINTS_PER_BATCH', 64)),
            )
        for p in self.model.parameters():
            p.requires_grad = False
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"[SAM2] backend ready: cfg={name}, ckpt={cfg.SAM2_CKPT_PATH}, "
            f"params={n_params/1e6:.1f}M, pps={cfg.SAM2_POINTS_PER_SIDE}"
        )

    @classmethod
    def get(cls, cfg):
        if cls._instance is None:
            cls._instance = cls(cfg)
        return cls._instance


class DINOv2Extractor(nn.Module):
    """冻结 DINOv2(本地权重) + 可训练投影层，输出 L2 归一化特征。

    1024 维读法由 pooling 决定：
      'gap'  = 全局平均池化
      'cls'  = DINOv2 [CLS] token
      'max'  = 通道级最大池化
      'attn' = 单 query 可学习注意力池化
      'mh_attn' = 多头注意力池化（默认）：H 个可学习 query 对 patch tokens 加权求和，
                  拼接后输入投影层
    """

    def __init__(self, model_name='dinov2_vitl14', proj_dim=512, pooling='attn',
                 attn_heads: int = 8, proj_hidden=None, unfreeze_last_n_blocks: int = 0, cfg=None,
                 dual_scale: bool = False, use_projection: bool = True):
        """unfreeze_last_n_blocks: 解冻DINOv2最后N个block(0=全部冻结)。
        例如vitl14共24块，设4则前20块冻结、后4块微调(小学习率)，从特征层增大类间裕度。
        cfg: 配置对象，用于读取PROJ_HIDDEN_DIMS等投影层配置。"""
        super().__init__()
        self.cfg = cfg
        self.dual_scale = bool(dual_scale)
        if self.dual_scale:
            print(f'[DINOv2Extractor] 双尺度特征提取: global(224) + local(448), 拼接后投影')
        self.backbone = DINOv2ViTBackbone(model_name=model_name, pretrained=True, freeze_ratio=1.0)
        feat_dim = self.backbone.feature_dim
        self.unfreeze_last_n_blocks = int(unfreeze_last_n_blocks)
        self.pooling = pooling if pooling in ('gap', 'mean', 'cls', 'max', 'attn', 'mh_attn', 'mask_mean') else 'mh_attn'
        self.use_projection = bool(use_projection)
        self.attn_heads = int(attn_heads)
        hidden = int(proj_hidden) if proj_hidden else proj_dim

        def _proj(in_dim):
            if self.cfg is not None and hasattr(self.cfg, 'PROJ_HIDDEN_DIMS'):
                hidden_dims = self.cfg.PROJ_HIDDEN_DIMS
            else:
                hidden_dims = [hidden]
            layers = []
            prev_dim = in_dim
            for h in hidden_dims:
                layers.append(nn.Linear(prev_dim, int(h)))
                layers.append(nn.GELU())
                prev_dim = int(h)
            layers.append(nn.Linear(prev_dim, proj_dim))
            layers.append(nn.LayerNorm(proj_dim))
            seq = nn.Sequential(*layers)
            for m in seq.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
            return seq

        if self.pooling == 'attn':
            self.attn_q = nn.Parameter(torch.randn(1, 1, feat_dim) * 0.1)
            self._pool_dim = feat_dim
            self.projector = _proj(feat_dim) if self.use_projection else None
        elif self.pooling == 'mh_attn':
            self.attn_qs = nn.Parameter(torch.randn(self.attn_heads, feat_dim) * 0.1)
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
            attn_out_dim = self.attn_heads * feat_dim + feat_dim
            if self.dual_scale:
                attn_out_dim = attn_out_dim * 2
            self.attn_norm = nn.LayerNorm(attn_out_dim // 2 if self.dual_scale else attn_out_dim)
            self._pool_dim = attn_out_dim
            self.projector = _proj(attn_out_dim) if self.use_projection else None
            cls_in = self._pool_dim if not self.use_projection else proj_dim
            n_aux = int(getattr(self.cfg, 'AUX_NUM_CLASSES', 20)) if self.cfg is not None else 20
            self.aux_classifier = nn.Sequential(
                nn.Linear(cls_in, 1024),
                nn.GELU(),
                nn.Linear(1024, n_aux),
            )
        else:
            self._pool_dim = feat_dim
            self.projector = _proj(feat_dim) if self.use_projection else None
            cls_in = self._pool_dim if not self.use_projection else proj_dim
            n_aux = int(getattr(self.cfg, 'AUX_NUM_CLASSES', 20)) if self.cfg is not None else 20
            self.aux_classifier = nn.Sequential(
                nn.Linear(cls_in, 1024),
                nn.GELU(),
                nn.Linear(1024, n_aux),
            )
        self.proj_dim = self._pool_dim if not self.use_projection else proj_dim
        if not self.use_projection and self.cfg is not None:
            try:
                self.cfg.PROJECTION_DIM = self.proj_dim
            except Exception:
                pass
        self._last_attn_entropy = None
        self.last_attn = None
        if self.unfreeze_last_n_blocks > 0:
            total_blocks = len(self.backbone.blocks)
            self.n_frozen_blocks = max(0, total_blocks - self.unfreeze_last_n_blocks)
            for p in self.backbone.parameters():
                p.requires_grad = False
            for i in range(self.n_frozen_blocks, total_blocks):
                for p in self.backbone.blocks[i].parameters():
                    p.requires_grad = True
            self.backbone.eval()
            for i in range(self.n_frozen_blocks, total_blocks):
                self.backbone.blocks[i].train(True)
            print(f'[DINOv2Extractor] 部分解冻: 前{self.n_frozen_blocks}块冻结, 后{self.unfreeze_last_n_blocks}块微调')
        else:
            self.n_frozen_blocks = None
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.train(False)

    def _pool_single(self, feats, mask_weights=None):
        """单尺度feature map -> 池化向量。feats: [N,D,Hp,Wp] -> [N, pool_dim]。"""
        if self.pooling == 'cls':
            raise NotImplementedError('cls pooling not supported in _pool_single')
        elif self.pooling == 'max':
            return feats.amax(dim=(2, 3))
        elif self.pooling == 'attn':
            b, d, hp, wp = feats.shape
            x = feats.flatten(2).transpose(1, 2)
            a = (x * self.attn_q).sum(-1) / float(d) ** 0.5
            a = a.softmax(dim=-1)
            self.last_attn = a
            vec = (x * a.unsqueeze(-1)).sum(1)
            ent = -(a * a.clamp(min=1e-9).log()).sum(-1) / np.log(a.size(-1))
            self._last_attn_entropy = float(ent.mean().item())
            return vec
        elif self.pooling == 'mh_attn':
            b, d, hp, wp = feats.shape
            x = feats.flatten(2).transpose(1, 2)
            logit_scale = self.logit_scale.clamp(-5, 5).exp()
            scores = torch.einsum('nld,hd->hnl', x, self.attn_qs) * logit_scale
            if mask_weights is not None:
                mw = mask_weights.unsqueeze(0).to(scores.device)
                scores = scores + (1.0 - mw) * (-1e9)
            a = scores.softmax(dim=-1)
            self.last_attn = a
            vecs = torch.einsum('hnl,nld->hnd', a, x)
            attn_out = vecs.permute(1, 0, 2).reshape(b, -1)
            max_out = feats.amax(dim=(2, 3))
            vec = torch.cat([attn_out, max_out], dim=1)
            vec = self.attn_norm(vec)
            ent = -(a * a.clamp(min=1e-9).log()).sum(-1) / np.log(a.size(-1))
            self._last_attn_entropy = float(ent.mean().item())
            return vec
        elif self.pooling == 'mask_mean':
            v_all = feats.flatten(2)
            if mask_weights is None:
                return v_all.mean(-1)
            w = mask_weights.to(v_all.device).clamp(min=0)
            s = w.sum(-1, keepdim=True)
            vec = (v_all * w.unsqueeze(1)).sum(-1) / s.clamp(min=1e-6)
            empty = s[:, 0] <= 0
            if bool(empty.any()):
                vec[empty] = v_all[empty].mean(-1)
            return vec
        else:
            return feats.mean(dim=(2, 3))

    def forward(self, crops, mask_weights=None):
        """crops: [N,3,C,W] 已归一化 -> [N,proj_dim] L2归一化向量。
        mask_weights: [N,L] 可选, 每个patch被掩码覆盖的比例(0~1), 用于
                      mh_attn 池化时背景patch注意力置零; L=patch数(Hp*Wp)。
        双尺度模式: 全局(224) + 局部放大(448) 分别池化后拼接，再投影。"""
        if self.n_frozen_blocks is None:
            with torch.no_grad():
                feats_global = self.backbone(crops)
        else:
            feats_global = self.backbone(crops, n_frozen_blocks=self.n_frozen_blocks)

        self._last_cls = self.backbone._last_cls
        self._last_max = feats_global.amax(dim=(2, 3)).detach()
        if not self.dual_scale:
            vec = self._pool_single(feats_global, mask_weights)
        else:
            crops_local = F.interpolate(crops, size=(448, 448), mode='bilinear', align_corners=False)
            if self.n_frozen_blocks is None:
                with torch.no_grad():
                    feats_local = self.backbone(crops_local)
            else:
                feats_local = self.backbone(crops_local, n_frozen_blocks=self.n_frozen_blocks)
            mw_local = None
            if mask_weights is not None:
                N, L = mask_weights.shape
                Hp = Wp = int(L ** 0.5)
                mw_2d = mask_weights.view(N, Hp, Wp)
                mw_2d = F.interpolate(mw_2d.unsqueeze(1), size=(Hp*2, Wp*2), mode='nearest').squeeze(1)
                mw_local = mw_2d.view(N, -1)
            vec_global = self._pool_single(feats_global, mask_weights)
            vec_local = self._pool_single(feats_local, mw_local)
            vec = torch.cat([vec_global, vec_local], dim=1)
        proj_out = vec if self.projector is None else self.projector(vec)
        self._last_proj_out = proj_out
        self._last_pooled = vec
        return F.normalize(proj_out, p=2, dim=1)


def _iou_pairwise(boxes_a, boxes_b):
    """boxes: [N,4] / [M,4] 均在图像像素坐标(xyxy) -> [N,M] IoU。"""
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros(boxes_a.shape[0], boxes_b.shape[0], device=boxes_a.device)
    x1 = torch.max(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = torch.max(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = torch.min(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = torch.min(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


def _unknown_gate_keep(iou_thr, min_area, max_ratio, score, area, H, W, cfg=None):
    """未知候选 objectness/面积门槛：True=保留。生成与缓存命中两条路径共用，
    保证 SAM2_UNKNOWN_* 阈值改动后对已有缓存也生效。

    大块豁免 objectness 门槛：背景块在缓存重滤时不得被误删，是否为背景由
    mask_objectness 在 filter_proposals 内决定。
    """
    if iou_thr > 0 and score < iou_thr:
        big = float(getattr(cfg, 'BG_SAMPLE_MIN_AREA_RATIO', 0.15)) * H * W if cfg is not None else 0.0
        return area >= big
    if min_area > 0 and area < min_area:
        return False
    if max_ratio > 0 and area > max_ratio * H * W:
        return False
    return True


class SAM2ISLModel(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or config
        self.cfg = cfg
        self.device = torch.device(cfg.DEVICE)
        self.crop_size = int(getattr(cfg, 'CROP_SIZE', 224))
        self.max_masks_per_img = int(getattr(cfg, 'SAM2_MAX_MASKS', 60))

        self.extractor = DINOv2Extractor(
            cfg.DINOV2_MODEL, cfg.PROJECTION_DIM,
            pooling=getattr(cfg, 'FEATURE_POOLING', 'mh_attn'),
            attn_heads=int(getattr(cfg, 'ATTN_HEADS', 8)),
            proj_hidden=int(getattr(cfg, 'PROJ_HIDDEN_DIM', 512)),
            unfreeze_last_n_blocks=int(getattr(cfg, 'DINOV2_UNFREEZE_LAST_N_BLOCKS', 0)),
            cfg=cfg,
            dual_scale=getattr(cfg, 'DUAL_SCALE_FEATURE', False),
            use_projection=bool(getattr(cfg, 'USE_PROJECTION', True)),
        ).to(self.device)
        self.obj_head_enable = bool(getattr(cfg, 'OBJ_HEAD_ENABLE', False))
        self.obj_head = None
        if self.obj_head_enable:
            in_dim = int(self.extractor.projector[0].in_features)
            self.obj_head = ObjectnessHead(
                in_dim,
                hidden=int(getattr(cfg, 'OBJ_HEAD_HIDDEN', 256)),
                dropout=float(getattr(cfg, 'OBJ_HEAD_DROPOUT', 0.1)),
            ).to(self.device)
            logger.info(f"[ObjHead] in_dim={in_dim} hidden={getattr(cfg,'OBJ_HEAD_HIDDEN',256)}")
        self._obj_steps = 0
        from sam2_dinov2_memo.objectness import ThingnessPrior, DualThingnessMLP
        self.thingness_enable = bool(getattr(cfg, 'THINGNESS_ENABLE', False))
        self.thingness_tasks = set(int(t) for t in getattr(cfg, 'THINGNESS_TASKS', [1, 2, 3, 4]))
        self.thingness_prior = None
        self.thingness_mlp = False
        _tp = getattr(cfg, 'THINGNESS_PRETRAIN', '') or ''
        if self.thingness_enable and _tp:
            try:
                _traw = torch.load(_tp, map_location=self.device)
                if 'state_dict' in _traw and 'in_dim' in _traw:
                    _m = DualThingnessMLP(int(_traw['in_dim']),
                                          hidden=int(_traw.get('hidden', 256)),
                                          dropout=float(_traw.get('dropout', 0.1)))
                    _m.load_state_dict(_traw['state_dict'])
                    self.thingness_prior = _m
                    self.thingness_mlp = True
                else:
                    self.thingness_prior = ThingnessPrior(
                        _traw['coef'].to(self.device), _traw['bias'].to(self.device))
                self.thingness_prior.eval()
                for _p in self.thingness_prior.parameters():
                    _p.requires_grad_(False)
                logger.info("[Thingness] 冻结复核层初始自 %s (feat_dim=%s, val_auc=%s, mlp=%s)"
                            % (_tp, _traw.get('feat_dim', _traw.get('in_dim', '?')),
                               _traw.get('val_auc', '?'), self.thingness_mlp))
            except Exception as _e:
                logger.warning("[Thingness] 复核层加载失败, 保持禁用: %s" % _e)
                self.thingness_prior = None
                self.thingness_mlp = False
        _pp = getattr(cfg, 'OBJ_HEAD_PRETRAIN', '') or ''
        if self.obj_head is not None and _pp:
            self.load_objhead_pretrain(_pp)
        self.use_decoupled_proto = bool(getattr(cfg, 'USE_DECOUPLED_PROTO', False))
        if self.use_decoupled_proto:
            self.prototype_lib = GMMPrototypeLibrary(
                device=self.device,
                feature_dim=cfg.PROJECTION_DIM,
                ema_alpha=float(getattr(cfg, 'DECOUPLED_EMA_ALPHA', 0.1)),
                min_known_samples=cfg.MIN_KNOWN_SAMPLES,
                unknown_proto_enable=cfg.UNKNOWN_PROTO_ENABLE,
                use_soft_assignment=bool(getattr(cfg, 'GMM_SOFT_ASSIGNMENT', True)),
                cfg=cfg,
            )
            self.prototype_lib.use_mahalanobis = bool(getattr(cfg, 'USE_MAHALANOBIS_SIM', False))
            print(f'[SAM2ISLModel] 使用解耦原型库（GMM-EM）+ 马氏距离={self.prototype_lib.use_mahalanobis}')
        else:
            self.prototype_lib = PrototypeLibrary(
                device=self.device,
                feature_dim=cfg.PROJECTION_DIM,
                min_nu_samples=cfg.MIN_NU_SAMPLES,
                min_known_samples=cfg.MIN_KNOWN_SAMPLES,
                unknown_proto_enable=cfg.UNKNOWN_PROTO_ENABLE,
                unknown_min_cluster_sim=getattr(cfg, 'UNKNOWN_CLUSTER_MIN_SIM', 0.0),
                proto_per_class_k=getattr(cfg, 'PROTO_PER_CLASS_K', 1),
                use_nn_sample=getattr(cfg, 'PROTO_USE_NN_SAMPLE', False),
                support_k=int(getattr(cfg, 'SUPPORT_TOP_K', 5)),
            )
        self.loss_fn = ISLLoss(cfg)
        self.global_step = 0
        self.ddp_rank = 0
        self.ddp_world = 1
        self.num_known_classes = config.get_num_known_classes()
        self.register_buffer('class_count_ema', torch.ones(self.num_known_classes))
        self._push_old = {'known': None, 'unknown': None, 'background': None}
        self._last_task_id = None
        self.bg_proto = None
        self.bg_buffer = []
        self.bg_n_dropped = 0
        from sam2_dinov2_memo.proposal import ALL_REASONS as _AR
        self.prop_reason_counts = {r: 0 for r in _AR}
        self._sam2_backend = None

    @staticmethod
    def _box_iou(box, boxes):
        """
        box: [x1,y1,x2,y2] 或 [1,4] np.array
        boxes: [N,4] np.array
        返回长度为 N 的 IoU 列表
        """
        box = np.asarray(box).reshape(-1, 4)
        boxes = np.asarray(boxes).reshape(-1, 4)
        x1 = np.maximum(box[:, 0:1], boxes[:, 0])
        y1 = np.maximum(box[:, 1:2], boxes[:, 1])
        x2 = np.minimum(box[:, 2:3], boxes[:, 2])
        y2 = np.minimum(box[:, 3:4], boxes[:, 3])
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_box = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area_box[:, None] + area_boxes - inter
        ious = inter / np.maximum(union, 1e-6)
        return ious[0]
    def _get_sam2(self):
        if self._sam2_backend is None:
            self._sam2_backend = _SAM2Backend.get(self.cfg)
        return self._sam2_backend

    def _cache_path(self, key: str, with_gt: bool = False, auto_enable: bool = True) -> str:
        cache_dir = getattr(self.cfg, 'SAM2_MASK_CACHE_DIR', None)
        if not cache_dir:
            return None
        fp = (f'{getattr(self.cfg, "IMAGE_SIZE", 600)}'
              f'|{getattr(self.cfg, "GT_IOU_MATCH_THRESH", 0.5)}'
              f'|{getattr(self.cfg, "SAM2_MAX_MASKS", 60)}'
              f'|{getattr(self.cfg, "SAM2_POINTS_PER_SIDE", 32)}'
              f'|{getattr(self.cfg, "SAM2_CROP_N_LAYERS", 0)}'
              f'|{getattr(self.cfg, "SAM2_MIN_MASK_AREA", 100)}'
              f'|{getattr(self.cfg, "SAM2_PART_IN_GT_THRESH", 0.8)}'
              f'|{getattr(self.cfg, "SAM2_ENABLE_MERGE", True)}'
              f'|{getattr(self.cfg, "SAM2_MERGE_SMALL_AREA_RATIO", 0.05)}'
              f'|{getattr(self.cfg, "SAM2_MERGE_CONTAINMENT_THRESH", 0.7)}'
              f'|{getattr(self.cfg, "SAM2_MERGE_MASK_IOU_THRESH", 0.3)}'
              f'|{getattr(self.cfg, "SAM2_MERGE_MAX_ITERATIONS", 3)}'
              f'|{getattr(self.cfg, "SAM2_MERGE_MIN_AREA", 100)}'
              f'|{getattr(self.cfg, "SAM2_MERGE_MAX_MASKS", 100)}'
              f'|{getattr(self.cfg, "SAM2_BG_FILTER_AREA_THRESH", 0.3)}'
              f'|{getattr(self.cfg, "SAM2_BG_FILTER_BOUNDARY_THRESH", 2)}'
              f'|{getattr(self.cfg, "SAM2_USE_SS_PROMPTS", False)}'
              f'|{getattr(self.cfg, "SAM2_SS_MAX_BOXES", 1200)}'
              f'|{getattr(self.cfg, "SAM2_SS_SCORE_THRESH", 0.5)}'
              f'|{getattr(self.cfg, "SAM2_SS_MIN_AREA", 100)}'
              f'|{getattr(self.cfg, "SAM2_USE_DENSE_OBJ_PROMPTS", False)}'
              f'|{getattr(self.cfg, "SAM2_DENSE_OBJ_CKPT", "")}'
              f'|{getattr(self.cfg, "SAM2_DENSE_OBJ_SCORE", 0.1)}'
              f'|{getattr(self.cfg, "SAM2_DENSE_OBJ_TOPK", 200)}')
        mode = 'gt' if with_gt else 'auto'
        digest = hashlib.md5(f'{key}|{mode}|{fp}'.encode('utf-8')).hexdigest()[:16]
        return os.path.join(cache_dir, f'{digest}.npz')

    def _load_mask_cache(self, key: str, with_gt: bool = False, auto_enable: bool = True):
        path = self._cache_path(key, with_gt, auto_enable)
        if path is None or not os.path.exists(path):
            return None
        try:
            data = np.load(path)
            if 'auto_bboxes' not in data:
                return None
            known_bboxes = [tuple(int(v) for v in b) for b in data['known_bboxes']]
            known_scores = [float(s) for s in data['known_scores']]
            auto_bboxes = [tuple(int(v) for v in b) for b in data['auto_bboxes']]
            auto_scores = [float(s) for s in data['auto_scores']]
            part_dropped = int(data['part_dropped'][0]) if 'part_dropped' in data.files else 0
            known_segs = None
            if 'known_rles' in data.files:
                known_segs = [_rle_to_seg(r)
                              for r in json.loads(data['known_rles'][0].decode('utf-8'))]
            auto_segs = None
            if 'auto_rles' in data.files:
                auto_segs = [_rle_to_seg(r)
                             for r in json.loads(data['auto_rles'][0].decode('utf-8'))]
            return (known_bboxes, known_scores, auto_bboxes, auto_scores,
                    part_dropped, known_segs, auto_segs)
        except Exception as _e:
            logger.warning(f"[SAM2] 缓存读取失败({_e})，重新生成")
            return None

    def _save_mask_cache(self, key: str, known_bboxes, known_scores,
                         auto_bboxes, auto_scores, with_gt: bool = False,
                         part_dropped: int = 0,
                         known_segs=None, auto_segs=None,
                         auto_enable: bool = True):
        path = self._cache_path(key, with_gt, auto_enable)
        if path is None:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f'{path}.tmp{os.getpid()}.npz'
            save_kwargs = dict(
                known_bboxes=np.asarray(known_bboxes, dtype=np.int32).reshape(-1, 4),
                known_scores=np.asarray(known_scores, dtype=np.float32),
                auto_bboxes=np.asarray(auto_bboxes, dtype=np.int32).reshape(-1, 4),
                auto_scores=np.asarray(auto_scores, dtype=np.float32),
                part_dropped=np.asarray([part_dropped], dtype=np.int32),
            )
            if known_segs is not None:
                save_kwargs['known_rles'] = np.array(
                    [json.dumps([_seg_to_rle(s) for s in known_segs]).encode('utf-8')])
            if auto_segs is not None:
                save_kwargs['auto_rles'] = np.array(
                    [json.dumps([_seg_to_rle(s) for s in auto_segs]).encode('utf-8')])
            np.savez(tmp, **save_kwargs)
            os.replace(tmp, path)
        except Exception as _e:
            logger.warning(f"[SAM2] 缓存写入失败({_e})")

    def _raw_amg_cache_path(self, key: str) -> str:
        cache_dir = getattr(self.cfg, 'SAM2_MASK_CACHE_DIR', None)
        if not cache_dir or not key:
            return None
        fp = (f'{getattr(self.cfg, "IMAGE_SIZE", 600)}'
              f'|{getattr(self.cfg, "SAM2_MAX_MASKS", 60)}'
              f'|{getattr(self.cfg, "SAM2_POINTS_PER_SIDE", 32)}'
              f'|{getattr(self.cfg, "SAM2_CROP_N_LAYERS", 0)}'
              f'|{getattr(self.cfg, "SAM2_MIN_MASK_AREA", 100)}')
        digest = hashlib.md5(f'raw|{key}|{fp}'.encode('utf-8')).hexdigest()[:16]
        return os.path.join(cache_dir, f'{digest}.npz')

    def _load_raw_amg(self, key: str):
        path = self._raw_amg_cache_path(key)
        if path is None or not os.path.exists(path):
            return None
        try:
            data = np.load(path)
            if 'raw_rles' not in data or 'raw_bboxes' not in data:
                return None
            bboxes = np.asarray(data['raw_bboxes'], dtype=np.int32).reshape(-1, 4)
            scores = np.asarray(data['raw_scores'], dtype=np.float32).reshape(-1)
            stabs = np.asarray(data['raw_stabs'], dtype=np.float32).reshape(-1)
            rle_list = json.loads(data['raw_rles'][0].decode('utf-8'))
            out = []
            for i, rle in enumerate(rle_list):
                b = bboxes[i]
                out.append({'segmentation': _rle_to_seg(rle),
                            'bbox': [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                            'predicted_iou': float(scores[i]),
                            'stability_score': float(stabs[i])})
            return out
        except Exception as _e:
            logger.warning(f"[SAM2] raw-AMG 缓存读取失败({_e})，重新生成")
            return None

    def _save_raw_amg(self, key: str, amasks) -> None:
        path = self._raw_amg_cache_path(key)
        if path is None or not amasks:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f'{path}.tmp{os.getpid()}.npz'
            bboxes = np.asarray([m['bbox'] for m in amasks], dtype=np.int32).reshape(-1, 4)
            scores = np.asarray([float(m.get('predicted_iou', 0.0)) for m in amasks],
                                dtype=np.float32)
            stabs = np.asarray([float(m.get('stability_score', 0.0)) for m in amasks],
                               dtype=np.float32)
            rle_list = [_seg_to_rle(np.asarray(m['segmentation'], dtype=bool))
                        for m in amasks]
            np.savez(tmp, raw_bboxes=bboxes, raw_scores=scores, raw_stabs=stabs,
                     raw_rles=np.array([json.dumps(rle_list).encode('utf-8')]))
            os.replace(tmp, path)
        except Exception as _e:
            logger.warning(f"[SAM2] raw-AMG 缓存写入失败({_e})")

    def _denorm_to_uint8(self, img_tensor):
        """img_tensor: [3,H,W] 0-1(ToTensor) -> np.uint8 HWC。"""
        img = (img_tensor.clamp(0, 1) * 255).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
        return np.ascontiguousarray(img)

    @torch.no_grad()
    def _ensure_sam2_image(self, backend, image_np):
        """同一张图只做一次 SAM2 图像编码。

        一次 forward 里，GT 框提示(已知源)与自动掩码(未知候选源)
        都要 set_image 同一张图；编码是纯函数且无副作用，第二次纯属重复。
        这里用对象同一性判定（不比较像素），同一引用就跳过。
        """
        if getattr(self, '_sam2_img_ref', None) is image_np:
            return
        backend.predictor.set_image(image_np)
        self._sam2_img_ref = image_np

    def _sam2_dual_source(self, image_np, gt_boxes_np=None, gt_labels_int=None,
                          auto_enable=True):
        """双源 SAM2 采样：GT 框提示(已知) + 自动掩码(未知候选)。

        参考 sam2_webcam_tracker.py 的核心调用范式：predictor.set_image() 对
        整图编码一次，再对(批)提示框 predict(box=..., multimask_output=False)
        复用图像特征做轻量掩码解码。

        返回 (known_bboxes, known_scores, known_segs, known_labels,
               auto_bboxes, auto_scores, auto_segs, n_part_dropped)：
          - known_*: 每个 GT 框一个实例(掩码紧致 bbox，掩码为空回退 GT 框)，
                     顺序与 gt_boxes_np 1:1 对齐，标签取自 gt_labels_int。
          - auto_*:  自动掩码发现的候选实例，两重过滤后保留：
                     (1) 与任一 GT 框 bbox-IoU >= 匹配阈值者剔除(已知来源已覆盖)；
                     (2) 掩码像素落在任一 GT 框内占比 >= SAM2_PART_IN_GT_THRESH 者
                         判为已知物体的部位(如头/手)，避免把已知物体的一部分当未知。
          - n_part_dropped: 被部位过滤剔除的候选数(可观测)。
        """
        H, W = image_np.shape[:2]
        backend = self._get_sam2()
        known_bboxes, known_scores, known_segs, known_labels = [], [], [], []
        auto_bboxes, auto_scores, auto_segs = [], [], []
        thr = float(getattr(self.cfg, 'GT_IOU_MATCH_THRESH', 0.5))
        part_thr = float(getattr(self.cfg, 'SAM2_PART_IN_GT_THRESH', 0.8))
        gt_n = 0 if gt_boxes_np is None else len(gt_boxes_np)
        n_part_dropped = 0

        if gt_n:
            clipped = np.clip(gt_boxes_np.astype(np.float32),
                              [0, 0, 0, 0], [W, H, W, H])
            backend = self._get_sam2()
            self._ensure_sam2_image(backend, image_np)
            masks, scores, _ = backend.predictor.predict(
                point_coords=None, point_labels=None, box=clipped,
                multimask_output=False,
            )
            masks = np.asarray(masks)
            if masks.ndim == 4:
                masks = masks[:, 0]
            elif masks.ndim == 3 and masks.shape[0] == 1:
                masks = np.expand_dims(masks[0], 0)
            scores = np.asarray(scores).reshape(-1)
            for i, seg in enumerate(masks):
                ys, xs = np.where(seg)
                if len(xs):
                    bbox = (int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1, int(ys.max()) + 1)
                else:
                    bbox = tuple(int(v) for v in clipped[i])
                known_bboxes.append(bbox)
                known_scores.append(float(scores[i] if i < len(scores) else 0.0))
                known_segs.append(seg)
                known_labels.append(int(gt_labels_int[i]) if gt_labels_int else None)

        amasks = []
        if auto_enable:
            _raw_key = getattr(self, '_cur_key', None)
            raw = self._load_raw_amg(_raw_key) if _raw_key else None
            if raw is not None:
                amasks = raw
            else:
                try:
                    amasks = backend.mask_generator.generate(image_np)
                except Exception as _e:
                    logger.warning(f"[SAM2] 自动掩码生成失败({_e})，未知来源跳过")
                    amasks = []
                if _raw_key:
                    self._save_raw_amg(_raw_key, amasks)
            if bool(getattr(self.cfg, 'SAM2_USE_SS_PROMPTS', False)):
                try:
                    amasks += self._ss_prompt_masks(backend, image_np, amasks)
                except Exception as _e:
                    logger.warning(f"[SAM2] SS 框提示生成失败({_e})，跳过")
            if bool(getattr(self.cfg, 'SAM2_USE_DENSE_OBJ_PROMPTS', False)):
                try:
                    amasks += self._dense_obj_prompt_masks(backend, image_np, amasks)
                except Exception as _e:
                    logger.warning(f"[SAM2] dense objectness 框提示生成失败({_e})，跳过")
        amasks.sort(key=lambda m: -float(m['predicted_iou']))
        _pd = __import__('os').environ.get('DUMP_PROP_DIR', '')
        _stage = {}
        if _pd:
            def _bx(ms):
                _o = []
                for _m in ms:
                    _b = _m.get('bbox')
                    if _b is None:
                        continue
                    _x, _y, _w, _h = [float(_v) for _v in _b]
                    _cb = _m.get('crop_box', (0, 0, W, H))
                    _o.append([_x, _y, _x + _w, _y + _h,
                               float(_m.get('predicted_iou', 0.0)),
                               float(_cb[0]), float(_cb[1]),
                               float(_cb[2]), float(_cb[3])])
                return _o
            _stage['raw'] = _bx(amasks)
        
        if amasks:
            from sam2_dinov2_memo.proposal import smart_merge_masks
            _w = amasks
            if _pd:
                _stage['top'] = _bx(_w)
            _pre = len(_w)
            _mc = 0
            if bool(getattr(self.cfg, 'SAM2_ENABLE_MERGE', True)):
                _w, _mc = smart_merge_masks(_w, H, W, self.cfg)
            amasks = _w
            logger.warning(f"[merge] merge={_mc} pre={_pre} post={len(amasks)}")

        grad_map, gray_img = self._grad_gray(image_np)
        from sam2_dinov2_memo.proposal import ALL_REASONS, filter_proposals
        _gate = ('SAM2_UNKNOWN_IOU_THRESH', 'SAM2_UNKNOWN_MIN_AREA',
                 'SAM2_UNKNOWN_MAX_AREA_RATIO')
        _old = {k: getattr(self.cfg, k, None) for k in _gate}
        self.cfg.SAM2_UNKNOWN_IOU_THRESH = 0.0
        self.cfg.SAM2_UNKNOWN_MIN_AREA = 0
        self.cfg.SAM2_UNKNOWN_MAX_AREA_RATIO = 1.0
        try:
            kept, counts = filter_proposals(
                amasks, H, W, self.cfg,
                gt_boxes=gt_boxes_np if gt_n else None,
                gt_segs=known_segs if gt_n else None,
                grad_map=grad_map, gray=gray_img)
        finally:
            for k, v in _old.items():
                if v is not None:
                    setattr(self.cfg, k, v)
        if _pd:
            _stage['known'] = [[float(_v) for _v in _b] + [float(_s)]
                               for _b, _s in zip(known_bboxes, known_scores)]

            def _egrad(_seg):
                try:
                    _s = _seg.astype(np.uint8)
                    _er = __import__('cv2').erode(_s, np.ones((3, 3), np.uint8), iterations=1)
                    _bd = (_s - _er).astype(bool)
                    if not _bd.any():
                        return 0.0
                    return float(grad_map[_bd].mean())
                except Exception:
                    return 0.0

            _kd = []
            for _it in kept:
                _sg = np.asarray(_it['seg'], dtype=bool)
                _os, _ib, _ic, _hi = mask_objectness(_sg, grad_map, gray_img, H, W, self.cfg)
                _kd.append([float(_v) for _v in _it['box']] +
                           [float(_it['score']), str(_it.get('tag', '?')),
                            float(_egrad(_sg)), float(_os),
                            float(_sg.sum()) / float(H * W),
                            float(gray_img[_sg].std()), float(_hi)])
            _stage['kept'] = _kd
        if bool(getattr(self.cfg, 'SAM2_ENABLE_SEMANTIC_HOLISTIC', False)):
            try:
                _sitems, _hstats = self._semantic_proposal_pipeline(
                    image_np, amasks, H, W, grad_map, gray_img,
                    gt_boxes=gt_boxes_np if gt_n else None,
                    gt_segs=known_segs if gt_n else None)
                _hstats['keep'] = len(kept)
                kept = [{'box': _it['box'], 'seg': _it['seg'],
                         'score': _it['score'], 'tag': 'object'} for _it in _sitems]
                logger.warning(f"[holistic] split={_hstats.get('n_split')} "
                               f"occ={_hstats.get('n_occ')} "
                               f"obj={_hstats.get('n_final')}")
            except Exception as _e:
                logger.warning(f"[holistic] 语义流水线fail({_e})，回退几何路径")
        for _r in ALL_REASONS:
            self.prop_reason_counts[_r] += counts[_r]
        n_part_dropped += counts.get('part', 0)
        for it in kept:
            if it['tag'] != 'object':
                continue
            x, y, x2, y2 = it['box']
            auto_bboxes.append((x, y, x2, y2))
            auto_scores.append(it['score'])
            auto_segs.append(it['seg'])
        if _pd:
            try:
                __import__('os').makedirs(_pd, exist_ok=True)
                _k = getattr(self, '_cur_key', None)
                _fn = str(_k) if _k is not None else 'nokey'
                with open(__import__('os').path.join(_pd, _fn + '.json'), 'w') as _f:
                    __import__('json').dump(_stage, _f)
            except Exception as _e:
                logger.warning(f'[PROP-DUMP] {_e}')
        return (known_bboxes, known_scores, known_segs, known_labels,
                auto_bboxes, auto_scores, auto_segs, n_part_dropped)

    def _ss_prompt_masks(self, backend, image_np, amg_masks):
        """Selective Search 紧框 -> SAM2 box-prompt 掩码（补 AMG 点网格召回）。

        步骤：SS fast 提案去重(top SAM2_SS_MAX_BOXES) -> 批解码 ->
        score>=SAM2_SS_SCORE_THRESH 保留 -> 与已有 AMG 掩码
        mask-IoU>=0.7 的剔除(算力与去重都省)。返回 AMG 格式 dict 列表，
        bbox 为 xywh、predicted_iou 用 box-prompt 的预测 IoU 分。
        """
        import cv2
        H, W = image_np.shape[:2]
        ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
        ss.setBaseImage(np.ascontiguousarray(image_np[:, :, ::-1]))
        ss.switchToSelectiveSearchFast()
        rects = ss.process()
        max_boxes = int(getattr(self.cfg, 'SAM2_SS_MAX_BOXES', 1200))
        min_area = int(getattr(self.cfg, 'SAM2_SS_MIN_AREA', 100))
        boxes, seen = [], set()
        for (x, y, w, h) in rects:
            key = (int(x), int(y), int(w), int(h))
            if key in seen:
                continue
            seen.add(key)
            if w * h >= min_area and w * h < 0.95 * W * H:
                boxes.append([x, y, x + w, y + h])
        if not boxes:
            return []
        boxes = np.asarray(boxes[:max_boxes], dtype=np.float32).reshape(-1, 4)

        self._ensure_sam2_image(backend, image_np)
        thr = float(getattr(self.cfg, 'SAM2_SS_SCORE_THRESH', 0.5))
        batch = int(getattr(self.cfg, 'SAM2_SS_BATCH', 32))
        cand = []
        for i in range(0, len(boxes), batch):
            b = torch.as_tensor(boxes[i:i + batch], device=self.device)
            m, sc, _ = backend.predictor.predict(
                point_coords=None, point_labels=None, box=b,
                multimask_output=False)
            m = np.asarray(m)
            if m.ndim == 4:
                m = m[:, 0]
            sc = np.asarray(sc).reshape(-1)
            for j in range(m.shape[0]):
                if float(sc[j]) < thr:
                    continue
                seg = np.asarray(m[j], dtype=bool)
                ys, xs = np.where(seg)
                if len(xs) < 20:
                    continue
                cand.append({
                    'bbox': [int(xs.min()), int(ys.min()),
                             int(xs.max() - xs.min() + 1),
                             int(ys.max() - ys.min() + 1)],
                    'segmentation': seg,
                    'predicted_iou': float(sc[j]),
                    'stability_score': float(sc[j]),
                    'area': int(seg.sum()),
                })
        if amg_masks:
            amg_segs = [np.asarray(m['segmentation'], dtype=bool) for m in amg_masks]
            out = []
            for c in cand:
                dup = False
                for s in amg_segs:
                    inter = float(np.logical_and(c['segmentation'], s).sum())
                    uni = float(c['area'] + int(s.sum()) - inter) + 1e-9
                    if inter / uni >= 0.7:
                        dup = True
                        break
                if not dup:
                    out.append(c)
            cand = out
        return cand

    def _dense_obj_prompt_masks(self, backend, image_np, amg_masks):
        """可训练 dense objectness 头 -> SAM2 框提示掩码（union 模式）。

        冻结 DINOv2 的 patch 特征图 -> FCOS 式 objectness/box 回归 ->
        局部极大解码紧框 -> 框提示 SAM2 出掩码，与 AMG 掩码按 mask-IoU>=0.7
        去重后并列进入统一过滤。监督只来自 COCO 标注框的"有无"（class-
        agnostic），不碰任务类别语义。返回 AMG 格式 dict 列表（bbox xywh）。
        开关/阈值：SAM2_USE_DENSE_OBJ_PROMPTS / SAM2_DENSE_OBJ_CKPT /
        SAM2_DENSE_OBJ_SCORE(0.1) / SAM2_DENSE_OBJ_TOPK(200)。
        """
        from PIL import Image as _PILImage
        from sam2_dinov2_memo.dense_obj import DenseObjectnessHead, decode_boxes
        H, W = image_np.shape[:2]
        if getattr(self, '_dense_obj_head', None) is None:
            ckpt_path = str(getattr(self.cfg, 'SAM2_DENSE_OBJ_CKPT',
                                    'dense_obj/dense_obj_ckpt_allcls.pt'))
            ck = torch.load(ckpt_path, map_location='cpu')
            head = DenseObjectnessHead(int(ck['in_dim']), 256, upsample=2).to(self.device)
            head.load_state_dict(ck['head'])
            head.eval()
            for _p in head.parameters():
                _p.requires_grad = False
            self._dense_obj_head = head
            self._dense_obj_size = int(ck.get('size', 640))
        size = self._dense_obj_size
        im = _PILImage.fromarray(image_np).resize((size, size), _PILImage.BILINEAR)
        t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        t = (t - mean) / std
        with torch.no_grad():
            feats = self.extractor.backbone(t[None].to(self.device))
            obj_l, reg = self._dense_obj_head(feats)
        stride = size / obj_l.shape[-1]
        thr = float(getattr(self.cfg, 'SAM2_DENSE_OBJ_SCORE', 0.1))
        topk = int(getattr(self.cfg, 'SAM2_DENSE_OBJ_TOPK', 200))
        b, _sc = decode_boxes(obj_l, reg, stride, score_thr=thr, topk=topk,
                              img_hw=(size, size))
        boxes = b.cpu().numpy().copy()
        if len(boxes) == 0:
            return []
        boxes[:, 0::2] *= W / size
        boxes[:, 1::2] *= H / size
        boxes = np.clip(boxes, [0, 0, 0, 0], [W, H, W, H]).astype(np.float32)

        self._ensure_sam2_image(backend, image_np)
        batch = int(getattr(self.cfg, 'SAM2_SS_BATCH', 32))
        cand = []
        for i in range(0, len(boxes), batch):
            bb = torch.as_tensor(boxes[i:i + batch], device=self.device)
            m, sc, _ = backend.predictor.predict(
                point_coords=None, point_labels=None, box=bb,
                multimask_output=False)
            m = np.asarray(m)
            if m.ndim == 4:
                m = m[:, 0]
            sc = np.asarray(sc).reshape(-1)
            for j in range(m.shape[0]):
                seg = np.asarray(m[j], dtype=bool)
                ys, xs = np.where(seg)
                if len(xs) < 20:
                    continue
                cand.append({
                    'bbox': [int(xs.min()), int(ys.min()),
                             int(xs.max() - xs.min() + 1),
                             int(ys.max() - ys.min() + 1)],
                    'segmentation': seg,
                    'predicted_iou': float(sc[j]),
                    'stability_score': float(sc[j]),
                    'area': int(seg.sum()),
                })
        if amg_masks:
            amg_segs = [np.asarray(m['segmentation'], dtype=bool) for m in amg_masks]
            out = []
            for c in cand:
                dup = False
                for s in amg_segs:
                    inter = float(np.logical_and(c['segmentation'], s).sum())
                    uni = float(c['area'] + int(s.sum()) - inter) + 1e-9
                    if inter / uni >= 0.7:
                        dup = True
                        break
                if not dup:
                    out.append(c)
            cand = out
        return cand

    @staticmethod
    def _mask_inside_gt_ratio(mask, gt_boxes_np) -> float:
        """候选掩码像素落在任一 GT 框内的占比（判部位 vs 独立物体）。

        部位(如头/手)几乎全部像素都在其所属 GT 框内 -> 接近 1.0；
        独立未知物体一般主要在 GT 框外 -> 接近 0.0。掩码级比 bbox 级更精确，
        不受候选 bbox 夹带背景像素的影响。
        """
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return 0.0
        total = float(len(xs))
        gt = np.asarray(gt_boxes_np, dtype=np.float32).reshape(-1, 4)
        in_x = (xs[:, None] >= gt[None, :, 0]) & (xs[:, None] < gt[None, :, 2])
        in_y = (ys[:, None] >= gt[None, :, 1]) & (ys[:, None] < gt[None, :, 3])
        inside = (in_x & in_y).any(axis=1)
        return float(inside.sum()) / total

    @staticmethod
    def _grad_gray(image_np):
        """图像灰度图 + Sobel 梯度幅值图，供提案物体性判据使用（每图算一次）。"""
        import cv2
        if image_np.ndim == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np
        gray = gray.astype(np.float32, copy=False)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.sqrt(gx * gx + gy * gy), gray

    def extract_instances(self, image_np, key=None, gt_boxes=None, gt_labels=None,
                          force_regen: bool = False, relax_auto_filter: bool = False,
                          auto_enable: bool = True):
        """双源实例提取 -> (instances, inst_known, inst_labels, n_part_dropped)。

        auto_enable: False 时关闭自动掩码源（只产 GT 提示的已知实例；背景仍走边角采样）。
            用于 task1 只开 GT 提示训练，避免未知/自动候选污染已知原型。True=双源(GT+自动)。

        instances: [(crop[3,H,W] 0-255, bbox_xyxy, seg_mask|None, score), ...]
        inst_known: list[bool]    True=GT提示已知实例, False=自动掩码未知候选
        inst_labels: list[int|None]   已知实例的 GT 标签(未知为 None)
        n_part_dropped: int   被"已知物体部位"过滤剔除的自动掩码候选数(可观测)

        gt_boxes(训练/有标注)提供时: GT 框做 SAM2 框提示出已知实例，自动掩码
        只保留与 GT 不重叠、且非已知物体部位的候选作未知来源(双源)。
        gt_boxes 为空时退化为纯自动掩码发现。

        key: 图像标识（路径/哈希），提供时将 SAM2 结果缓存到磁盘并在后续复用。

        force_regen: True 时忽略磁盘缓存，强制重新运行 SAM2 生成掩码
            （用于阈值/参数变更后需重跑，或缓存被污染时）。
        relax_auto_filter: True 时跳过 SAM2_UNKNOWN_* 面积/置信度质量门槛，
            放行全部自动掩码候选（仅推理/可视化用）。宽松模式下不写入磁盘缓存，
            避免污染训练用缓存。
        """
        use_gt = bool(getattr(self.cfg, 'SAM2_GT_PROMPT_ENABLE', True)) and gt_boxes is not None
        if use_gt and torch.is_tensor(gt_boxes):
            use_gt = bool(gt_boxes.numel() > 0)
        elif use_gt:
            use_gt = bool(len(gt_boxes) > 0)

        self._cur_key = key
        part_dropped = 0
        cached = None
        if key and not force_regen:
            cached = self._load_mask_cache(key, with_gt=use_gt, auto_enable=auto_enable)
        if cached is not None:
            (known_bboxes, known_scores, auto_bboxes, auto_scores,
             part_dropped, known_segs, auto_segs) = cached
            known_labels = self._as_label_list(gt_labels)
            H, W = image_np.shape[:2]
            kept_idx = list(range(len(auto_bboxes)))
            auto_bboxes = [auto_bboxes[i] for i in kept_idx]
            auto_scores = [auto_scores[i] for i in kept_idx]
            if auto_segs is not None:
                auto_segs = [auto_segs[i] for i in kept_idx]
            if bool(getattr(self.cfg, 'MASK_HIERARCHY_SUPPRESS', True)) and auto_segs:
                bg_ratio = float(getattr(self.cfg, 'BG_SAMPLE_MIN_AREA_RATIO', 0.15))
                h_idx = self._suppress_contained_masks(
                    auto_bboxes, auto_scores, auto_segs,
                    contain_thresh=float(getattr(self.cfg, 'MASK_CONTAIN_THRESH', 0.9)),
                    area_ratio_thresh=float(getattr(self.cfg, 'MASK_AREA_RATIO_THRESH', 0.5)),
                    max_suppressor_area=bg_ratio * H * W)
                auto_bboxes = [auto_bboxes[i] for i in h_idx]
                auto_scores = [auto_scores[i] for i in h_idx]
                auto_segs = [auto_segs[i] for i in h_idx]
        else:
            gt_np = None
            if use_gt:
                gt_np = (gt_boxes.detach().cpu().numpy().astype(np.float32)
                         if torch.is_tensor(gt_boxes) else np.asarray(gt_boxes, dtype=np.float32))
            (known_bboxes, known_scores, known_segs, known_labels,
             auto_bboxes, auto_scores, auto_segs, part_dropped) = self._sam2_dual_source(
                image_np, gt_np, self._as_label_list(gt_labels), auto_enable=auto_enable)

            H, W = image_np.shape[:2]
            if bool(getattr(self.cfg, 'MASK_HIERARCHY_SUPPRESS', True)) and auto_segs:
                bg_ratio = float(getattr(self.cfg, 'BG_SAMPLE_MIN_AREA_RATIO', 0.15))
                h_idx = self._suppress_contained_masks(
                    auto_bboxes, auto_scores, auto_segs,
                    contain_thresh=float(getattr(self.cfg, 'MASK_CONTAIN_THRESH', 0.9)),
                    area_ratio_thresh=float(getattr(self.cfg, 'MASK_AREA_RATIO_THRESH', 0.5)),
                    max_suppressor_area=bg_ratio * H * W)
                auto_bboxes = [auto_bboxes[i] for i in h_idx]
                auto_scores = [auto_scores[i] for i in h_idx]
                auto_segs = [auto_segs[i] for i in h_idx]
            if key and not relax_auto_filter and (known_bboxes or auto_bboxes):
                self._save_mask_cache(key, known_bboxes, known_scores,
                                      auto_bboxes, auto_scores, with_gt=use_gt,
                                      part_dropped=part_dropped,
                                      known_segs=known_segs, auto_segs=auto_segs,
                                      auto_enable=auto_enable)

        if not auto_enable:
            auto_bboxes, auto_scores, auto_segs = [], [], []

        instances, inst_known, inst_labels = [], [], []
        for i, (x, y, x2, y2) in enumerate(known_bboxes):
            x, y, x2, y2 = (max(0, int(v)) for v in (x, y, x2, y2))
            crop = image_np[y:y2, x:x2, :].copy()
            if crop.size == 0:
                continue
            seg = known_segs[i] if known_segs is not None else None
            if seg is not None:
                seg_crop = self._crop_seg(seg, y, y2, x, x2, image_np.shape[:2])
                if seg_crop.sum() > 0:
                    crop[~seg_crop] = _IMAGENET_MEAN_U8
            instances.append((torch.from_numpy(crop).permute(2, 0, 1).float(),
                              [x, y, x2, y2], seg, known_scores[i]))
            inst_known.append(True)
            inst_labels.append(known_labels[i] if (known_labels and i < len(known_labels)) else None)
        for i, (x, y, x2, y2) in enumerate(auto_bboxes):
            x, y, x2, y2 = (max(0, int(v)) for v in (x, y, x2, y2))
            crop = image_np[y:y2, x:x2, :].copy()
            if crop.size == 0:
                continue
            seg = auto_segs[i] if auto_segs is not None else None
            if seg is not None:
                seg_crop = self._crop_seg(seg, y, y2, x, x2, image_np.shape[:2])
                if seg_crop.sum() > 0:
                    crop[~seg_crop] = _IMAGENET_MEAN_U8
            instances.append((torch.from_numpy(crop).permute(2, 0, 1).float(),
                             [x, y, x2, y2], seg, auto_scores[i]))
            inst_known.append(False)
            inst_labels.append(None)
        return instances, inst_known, inst_labels, part_dropped

    @staticmethod
    def _as_label_list(gt_labels):
        if gt_labels is None:
            return None
        if torch.is_tensor(gt_labels):
            return [int(v) for v in gt_labels.cpu().tolist()]
        return [int(v) for v in gt_labels]

    @staticmethod
    def _crop_seg(seg, y, y2, x, x2, img_hw):
        """把 seg 掩码对齐到原图分辨率后按框裁剪。

        SAM2 掩码偶发与原图分辨率有 1px 漂移, 直接 [y:y2,x:x2] 会让布尔索引维度
        不匹配而崩溃(如 73 vs 74)。这里先 resize 到 img_hw 再切, 两路(crop!)防御。
        """
        s = np.asarray(seg, dtype=bool)
        if s.ndim == 2 and (s.shape[0] != int(img_hw[0]) or s.shape[1] != int(img_hw[1])):
            try:
                import cv2 as _cv
                s = _cv.resize(s.astype(np.uint8), (int(img_hw[1]), int(img_hw[0])),
                               interpolation=_cv.INTER_NEAREST).astype(bool)
            except Exception:
                return np.zeros((max(0, y2 - y), max(0, x2 - x)), dtype=bool)
        return s[y:y2, x:x2]

    @staticmethod
    def _suppress_contained_masks(auto_bboxes, auto_scores, auto_segs,
                                    contain_thresh=0.9, area_ratio_thresh=0.5,
                                    max_suppressor_area=None):
        """掩码层级抑制：被大掩码包含的小碎片掩码过滤（部位过滤）。

        规则：对所有自动掩码按面积降序遍历，若当前掩码被已保留的某个大掩码
        包含（像素覆盖率>=contain_thresh）且面积 < 大掩码面积*area_ratio_thresh，
        则剔除。直击"狗爪子/飞机螺旋桨被单独框出"的碎片化问题。

        max_suppressor_area: 超过此面积的掩码(大块background, 如天空/地面/大飞机)
            不用来抑制其他掩码, 避免推理时大飞机的background掩码误删小飞机等独立物体。
            例外: 候选掩码bbox完全落在抑制器bbox内时仍抑制(大物体内部的部位碎片,
            如机翼/机身局部, bbox不会超出物体本身), 补推理无GT时大物体碎片漏网的盲区。
            None=不限制(旧行为)。

        返回保留的索引列表（原顺序）。
        """
        if not auto_segs or len(auto_segs) <= 1:
            return list(range(len(auto_bboxes)))
        seg_bools = [np.asarray(s, dtype=bool) if s is not None else None for s in auto_segs]
        areas = [s.sum() if s is not None else 0 for s in seg_bools]
        order = sorted(range(len(seg_bools)), key=lambda i: -areas[i])
        kept = []
        for idx in order:
            seg = seg_bools[idx]
            area = areas[idx]
            if seg is None or area == 0:
                kept.append(idx)
                continue
            is_contained = False
            for kept_idx in kept:
                kept_seg = seg_bools[kept_idx]
                if kept_seg is None:
                    continue
                if max_suppressor_area is not None and areas[kept_idx] >= max_suppressor_area:
                    ys, xs = np.where(seg)
                    yk, xk = np.where(kept_seg)
                    if not xs.size or not xk.size:
                        continue
                    if not (xs.min() >= xk.min() and xs.max() <= xk.max()
                            and ys.min() >= yk.min() and ys.max() <= yk.max()):
                        continue
                overlap = float(np.logical_and(seg, kept_seg).sum())
                if (overlap / max(area, 1) >= contain_thresh
                        and area < areas[kept_idx] * area_ratio_thresh):
                    is_contained = True
                    break
            if not is_contained:
                kept.append(idx)
        return sorted(kept)

    def get_overall_proposals(self, image_np, key=None, auto_enable=True):
        """整体提议：全量 AMG 池去 重复/碎片/非物体 后的高质整体提议(filter_proposals 输出)。

        处理流程：
          - 使用全量 raw AMG 池，不进行 top-100 截断（全量 raw → smart_merge_masks → filter_proposals）。
          - 不传入 GT：gt_boxes/gt_segs 均为 None，跳过 GT 认领。
          - 关闭阶段 1a 质量/几何门：SAM2_UNKNOWN_IOU_THRESH=0 / MIN_AREA=0 /
            MAX_AREA_RATIO=1.0，只保留阶段 1b NMS 去重、阶段 2 整体性剪枝和
            阶段 3 mask_objectness。
        因此整体提议 ≈ raw 池的规模和覆盖，但每个提议更整体、更干净。
        返回 (auto_bboxes, auto_scores, auto_segs)。
        """
        if key:
            self._cur_key = key
        backend = self._get_sam2()
        _raw_key = getattr(self, '_cur_key', None)
        raw = self._load_raw_amg(_raw_key) if _raw_key else None
        if raw is None:
            if bool(getattr(self.cfg, 'SAM2_AMG_BF16_GENERATE', False)):
                import torch
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    raw = backend.mask_generator.generate(image_np)
            else:
                raw = backend.mask_generator.generate(image_np)
            if _raw_key:
                self._save_raw_amg(_raw_key, raw)
        if not raw:
            return [], [], []
        H, W = image_np.shape[:2]
        grad_map, gray = self._grad_gray(image_np)
        from sam2_dinov2_memo.proposal import filter_proposals, smart_merge_masks
        if raw and bool(getattr(self.cfg, 'SAM2_ENABLE_MERGE', True)):
            raw, _ = smart_merge_masks(raw, H, W, self.cfg)
        _gate = ('SAM2_UNKNOWN_IOU_THRESH', 'SAM2_UNKNOWN_MIN_AREA',
                 'SAM2_UNKNOWN_MAX_AREA_RATIO')
        _old = {k: getattr(self.cfg, k, None) for k in _gate}
        self.cfg.SAM2_UNKNOWN_IOU_THRESH = 0.0
        self.cfg.SAM2_UNKNOWN_MIN_AREA = 0
        self.cfg.SAM2_UNKNOWN_MAX_AREA_RATIO = 1.0
        try:
            kept, _ = filter_proposals(raw, H, W, self.cfg,
                                       gt_boxes=None, gt_segs=None,
                                       grad_map=grad_map, gray=gray)
        finally:
            for k, v in _old.items():
                if v is not None:
                    setattr(self.cfg, k, v)
        auto_bboxes = [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in (k['box'] for k in kept)]
        auto_scores = [float(k['score']) for k in kept]
        auto_segs = [np.asarray(k['seg'], dtype=bool) for k in kept]
        return auto_bboxes, auto_scores, auto_segs

    def _resize_and_normalize(self, crop_tensor, target_size=None):
        """crop [3,H,W] 0-255 -> [3,target_size,target_size] 归一化。

        等比例缩放 + 灰色画布居中粘贴（不拉伸变形）。
        灰色画布用ImageNet均值(0-255)，归一化后为0，不引入额外信号。
        target_size: 输出尺寸，默认self.crop_size(224)。双尺度时传448。
        """
        if target_size is None:
            target_size = self.crop_size
        _, H, W = crop_tensor.shape

        scale = min(target_size / H, target_size / W)
        new_H, new_W = max(1, int(H * scale)), max(1, int(W * scale))

        resized = F.interpolate(
            crop_tensor.unsqueeze(0), size=(new_H, new_W),
            mode='bilinear', align_corners=False,
        ).squeeze(0)

        mean_u8 = torch.tensor([0.485 * 255, 0.456 * 255, 0.406 * 255],
                                device=crop_tensor.device).view(3, 1, 1)
        canvas = mean_u8.expand(3, target_size, target_size).clone()

        y_offset = (target_size - new_H) // 2
        x_offset = (target_size - new_W) // 2
        canvas[:, y_offset:y_offset+new_H, x_offset:x_offset+new_W] = resized

        mean = torch.tensor([0.485, 0.456, 0.406], device=canvas.device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=canvas.device).view(3, 1, 1)
        return (canvas / 255.0 - mean) / std

    def _compute_patch_mask_weights(self, segs, bboxes, patch_size):
        """每实例每patch的掩码覆盖率 -> [N, L], L=(crop_size//patch_size)^2。

        segs: list[None|bool[H,W]] 全图掩码; bboxes: list[[x,y,x2,y2]]。
        与 extractor 的 feats 空间维度(Hp*Wp)对齐, 供 mh_attn 掩码加权池化。
        """
        ps = int(patch_size)
        hp = wp = self.crop_size // ps
        N = len(segs)
        w = torch.zeros(N, hp * wp, device=self.device)
        for i, (seg, bbox) in enumerate(zip(segs, bboxes)):
            if seg is None or bbox is None:
                continue
            x, y, x2, y2 = (max(0, int(v)) for v in bbox)
            seg_crop = np.asarray(seg, dtype=bool)[y:y2, x:x2]
            if seg_crop.size == 0 or not seg_crop.any():
                continue
            t = torch.from_numpy(seg_crop.astype(np.float32)).to(self.device)
            t = t.unsqueeze(0).unsqueeze(0)
            cov = F.interpolate(t, size=(hp, wp), mode='area').squeeze(0).squeeze(0)
            if bool(getattr(self.cfg, 'MASK_WEIGHTS_BINARY', True)):
                thr = float(getattr(self.cfg, 'MASK_WEIGHTS_THRESH', 0.5))
                cov = (cov > thr).float()
            w[i] = cov.flatten()
        return w

    def mask_feats(self, image_np, segs, batch=64):
        """任意掩码 -> [N, PROJECTION_DIM] L2 归一化特征（与训练建库同一路径）。

        对每个掩码做 masked-crop（背景像素填 ImageNet 均值）→ _resize_and_normalize
        → extractor（带 patch 掩码加权池化）。语义不可分解检验(resolve)用它取 d(R,P)，
        保证与 known/unknown 原型库同特征空间，距离才可比。
        segs: list[bool[H,W]] 全图掩码。返回 [N,D] 已 L2 归一化。
        """
        N = len(segs)
        if N == 0:
            return torch.zeros(0, self.cfg.PROJECTION_DIM, device=self.device)
        use_mw = bool(getattr(self.cfg, 'MASK_WEIGHTED_ATTN', True))
        H_f, W_f = image_np.shape[:2]
        segs_norm = []
        for seg in segs:
            s = np.asarray(seg, dtype=bool)
            if s.ndim == 2 and (s.shape[0] != H_f or s.shape[1] != W_f):
                try:
                    import cv2 as _cv
                    s = _cv.resize(s.astype(np.uint8), (W_f, H_f),
                                   interpolation=_cv.INTER_NEAREST).astype(bool)
                except Exception:
                    s = np.zeros((H_f, W_f), dtype=bool)
            segs_norm.append(s)
        bboxes, crops, zero_idx = [], [], []
        for seg in segs_norm:
            ys, xs = np.where(seg)
            if len(xs) == 0:
                bboxes.append(None); crops.append(None); zero_idx.append(True)
                continue
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            bboxes.append([x1, y1, x2, y2])
            crop = image_np[y1:y2, x1:x2, :].copy()
            seg_roi = seg[y1:y2, x1:x2]
            if seg_roi.any():
                crop[~seg_roi] = _IMAGENET_MEAN_U8
            crops.append(crop)
            zero_idx.append(False)
        mw = None
        if use_mw:
            mw = self._compute_patch_mask_weights(segs_norm, bboxes,
                                                  self.extractor.backbone.patch_size)
        feats = []
        for j in range(0, N, batch):
            items, idxs = [], []
            for k in range(j, min(j + batch, N)):
                c = crops[k]
                if c is None:
                    c = np.full((self.crop_size, self.crop_size, 3),
                                _IMAGENET_MEAN_U8, np.uint8)
                items.append(self._resize_and_normalize(
                    torch.from_numpy(c).permute(2, 0, 1).float()).to(self.device))
                idxs.append(k)
            cb = torch.stack(items)
            _mw = mw[idxs] if mw is not None else None
            feats.append(self.extractor(cb, mask_weights=_mw))
        out = torch.cat(feats, 0)
        for i, z in enumerate(zero_idx):
            if z:
                out[i] = 0.0
        return out

    def _thingness_pool_feats(self, img_np, segs):
        """thingness 复核层专用特征: 全图 518px pool_mask, 与 _last_pooled(224 crop) 解耦。

        先验是在全图池化(518px)空间训练的, 而 _last_pooled 是低分辨率 224px 裁剪池化
        (两者背景 cos 仅 0.186), 强行让 thingness 打 _last_pooled 会塌(部署 AUC 0.669)。
        故这里独立: 对整图做一次 DINOv2 前向, 每提议区域在 518px 特征图上做 mask 池化,
        回到先验的训练空间(部署 AUC ~0.82)。只在 thingness 启用时调用。
        """
        import cv2
        H, W = img_np.shape[:2]
        DINO, DM, DS = 518, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        t = cv2.resize(img_np, (DINO, DINO), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(t).permute(2, 0, 1).float() / 255.0
        t = ((t - torch.tensor(DM).view(3, 1, 1)) / torch.tensor(DS).view(3, 1, 1))
        with torch.no_grad():
            f = self.extractor.backbone(t[None].to(self.device))[0]
        C, h, w = f.shape
        F = f.detach().cpu().numpy().reshape(C, -1)
        out = []
        for seg in segs:
            mw = cv2.resize(seg.astype(np.float32), (w, h),
                            interpolation=cv2.INTER_AREA)
            mm = mw > 0.5
            if mm.sum():
                out.append(F[:, mm.reshape(-1)].mean(1))
            elif mw.sum() > 0:
                out.append(F[:, int(mw.reshape(-1).argmax())])
            else:
                out.append(F.mean(1))
        return out

    def _thingness_pool_feats_batch(self, img_nps, segs_list):
        """批量版 _thingness_pool_feats: 整批图一次 backbone 前向, 逐图池化。

        原实现每图一次 backbone(t[None]) 前向(B 次小前向); 因所有图都 resize 到固定
        518x518, 可堆成 [B,3,518,518] 一次前向。backbone 为冻结 DINOv2(ViT, LayerNorm,
        无 batch 相关 norm), 故批量前向与逐图前向的特征逐位相同, 只省重复计算。
        返回与 segs_list 逐图逐区域对齐的池化特征列表。
        """
        import cv2
        if not img_nps:
            return []
        DINO, DM, DS = 518, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        DMv = torch.tensor(DM).view(1, 3, 1, 1)
        DSv = torch.tensor(DS).view(1, 3, 1, 1)
        ts = []
        for img_np in img_nps:
            t = cv2.resize(img_np, (DINO, DINO), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(t).permute(2, 0, 1).float() / 255.0
            ts.append(((t - DMv[0]) / DSv[0]))
        T = torch.stack(ts).to(self.device)
        with torch.no_grad():
            Fb = self.extractor.backbone(T)
        C, h, w = Fb.shape[1], Fb.shape[2], Fb.shape[3]
        out = []
        for b, seq in enumerate(segs_list):
            F = Fb[b].detach().cpu().numpy().reshape(C, -1)
            for seg in seq:
                mw = cv2.resize(seg.astype(np.float32), (w, h),
                                interpolation=cv2.INTER_AREA)
                mm = mw > 0.5
                if mm.sum():
                    out.append(F[:, mm.reshape(-1)].mean(1))
                elif mw.sum() > 0:
                    out.append(F[:, int(mw.reshape(-1).argmax())])
                else:
                    out.append(F.mean(1))
        return out

    def _geom_feats(self, segs, bboxes, H, W):
        """几何标量 -> [N,5]: 面积比(对数)/宽高比(对数)/填充率/归一化中心xy。

        供 V4 双视图 thingness 用: 直接回答"全局平均池化丢失边界/形状"的批评。
        bbox 一律从掩码自身的紧致范围推导(保证 fill<=1、形状自洽、不依赖传入 box 一致性)。
        量级与 1024+512 图像特征相差大, 靠 MLP 首层权重吸收, 故第一层不接 LayerNorm。
        """
        N = len(segs)
        out = np.zeros((N, 5), np.float32)
        for i, seg in enumerate(segs):
            ys, xs = np.where(seg)
            if len(xs) == 0:
                continue
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            bw = float(x2 - x1); bh = float(y2 - y1)
            area = float(seg.sum())
            out[i] = [
                float(np.log10(area / max(1.0, float(H * W)) + 1e-6)),
                float(np.clip(np.log((bw + 1.0) / (bh + 1.0)), -3.0, 3.0)),
                float(np.clip(area / max(1.0, bw * bh), 0.0, 1.0)),
                float(((x1 + x2) * 0.5 / W - 0.5) * 2.0),
                float(((y1 + y2) * 0.5 / H - 0.5) * 2.0),
            ]
        return out

    def _thingness_dual_feats(self, img_np, segs, bboxes=None):
        """V4 双视图 thingness 特征: concat(whole518_L2, crop224_L2, geom) -> [N, 1024+512+5]。

        whole518 = _thingness_pool_feats(全图 518px 池化, 与 v2/v3 先验同空间)。
        crop224  = mask_feats(masked-crop + mask-attention 池化, 捕捉局部边界/形状)。
        geom     = _geom_feats(面积/宽高比/填充/位置)。
        训练与部署共用本方法, 保证 MLP 特征空间一致。
        """
        if len(segs) == 0:
            return np.zeros((0, 1024 + 512 + 5), np.float32)
        w = self._thingness_pool_feats(img_np, segs)
        w = np.stack([v / (np.linalg.norm(v) + 1e-9) for v in w])
        c = self.mask_feats(img_np, segs).detach().cpu().numpy()
        g = self._geom_feats(segs, bboxes, img_np.shape[0], img_np.shape[1])
        return np.concatenate([w, c, g], axis=1).astype(np.float32)

    def _holistic_lib(self):
        """known+unknown 原型拼接成 numpy 库（L2 归一化），供 holistic.resolve 用。"""
        from sam2_dinov2_memo import holistic as H
        parts = []
        for getter in (self.prototype_lib.get_known_prototypes,
                       self.prototype_lib.get_unknown_prototypes):
            try:
                _l, c = getter()
            except Exception:
                c = None
            if c is not None and len(c):
                parts.append(np.asarray(c.detach().cpu().numpy(), np.float32))
        if not parts:
            return np.zeros((0, self.cfg.PROJECTION_DIM), np.float32)
        return H.l2norm(np.concatenate(parts, 0))

    def _semantic_proposal_pipeline(self, image_np, amasks, H, W, grad_map, gray,
                                    gt_boxes=None, gt_segs=None):
        """两层架构（§2 规格）：L1 掩码级规整，L2 整体性判定。

        L1（几何生成候选，语义确认）:
          raw → split_saddles → smart_merge_masks → occlusion_merge
          → filter_proposals（富候选:几何/质量/背景抑制+物体性提纯）
          → 对每个候选 semantic resolve 确认整体性。
        L2（几何给搜索空间，语义给判据）:
          boxtree_whole：几何包含树 = 搜索空间，语义不可分解 resolve = 判据
          决定「一物体+部件(留父丢子)」vs「一群物体(留子)」。

        split 必须先于 merge（规格 5.1 顺序依赖）。
        返回 (items, stats)，items 为最终 object 候选 {seg,box,score,tag:'object'}。
        仅在 SAM2_ENABLE_SEMANTIC_HOLISTIC=True 时由提议路径调用。
        """
        from sam2_dinov2_memo.proposal import (smart_merge_masks, split_saddles,
                                               occlusion_merge, filter_proposals,
                                               filter_thin_strips, filter_large_bg,
                                               fragment_merge, filter_small_noise,
                                               filter_sem_bg, _lab_of)
        from sam2_dinov2_memo import holistic as HOL

        lib = self._holistic_lib()
        feat_cache = {}
        feat_fn = (HOL.make_feat_fn(self, image_np, cache=feat_cache)
                   if lib.shape[0] > 0 else None)
        tau = float(getattr(self.cfg, 'SAM2_HOLISTIC_TAU', 0.0))
        max_depth = int(getattr(self.cfg, 'SAM2_HOLISTIC_MAX_DEPTH', 3))
        area_ratio = float(getattr(self.cfg, 'SAM2_HOLISTIC_MIN_AREA_RATIO', 0.005))

        raw = [np.asarray(m['segmentation'], dtype=bool) for m in amasks]
        raw = filter_thin_strips(raw, H, W, self.cfg)
        raw = filter_large_bg(raw, H, W, self.cfg)
        raw, n_frag = fragment_merge(raw, H, W, self.cfg)
        raw, n_small = filter_small_noise(raw, H, W, self.cfg)
        if feat_fn is not None and raw:
            _rf = self.mask_feats(image_np, raw).detach().cpu().numpy()
            for _m, _f in zip(raw, _rf):
                feat_cache.setdefault(np.asarray(_m, bool).tobytes(), _f)
        raw, n_sem = filter_sem_bg(raw, H, W, self.cfg, feat_fn, lib,
                                   grad_map=grad_map, gray=gray)
        segs, n_split = split_saddles(raw, H, W, self.cfg, img_lab=_lab_of(image_np))
        _d = [{'segmentation': s, 'predicted_iou': 1.0, 'stability_score': 0.0}
              for s in segs]
        _d, _mc = smart_merge_masks(_d, H, W, self.cfg)
        segs = [np.asarray(x['segmentation'], dtype=bool) for x in _d]
        feats = self.mask_feats(image_np, segs).detach().cpu().numpy()
        if feat_fn is not None:
            for _m, _f in zip(segs, feats):
                feat_cache.setdefault(np.asarray(_m, bool).tobytes(), _f)
        segs, n_occ = occlusion_merge(
            [(s, None) for s in segs], H, W, self.cfg,
            img_lab=_lab_of(image_np), feat_vecs=feats)
        n_occ_in = n_occ

        am_d = []
        for s in segs:
            ys, xs = np.where(s)
            if len(xs) == 0:
                continue
            x1, y1 = int(xs.min()), int(ys.min())
            x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
            am_d.append({'segmentation': s.astype(np.uint8),
                         'predicted_iou': 1.0, 'stability_score': 0.0,
                         'bbox': [x1, y1, x2 - x1, y2 - y1]})
        kept, counts = filter_proposals(am_d, H, W, self.cfg,
                                        grad_map=grad_map, gray=gray,
                                        gt_boxes=gt_boxes, gt_segs=gt_segs)
        cands = [dict(k) for k in kept]
        n_cand = len(cands)

        items = []
        for c in cands:
            R = c['seg']
            if R.sum() / float(H * W) < area_ratio:
                continue
            res = (HOL.resolve(R, segs, lib, tau, feat_fn, max_depth=max_depth)
                   if feat_fn is not None else [R])
            for w in res:
                if w.sum() / float(H * W) < area_ratio:
                    continue
                ys, xs = np.where(w)
                bx = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                items.append({'seg': w, 'box': bx, 'score': c['score'], 'tag': 'object'})
        n_confirm = len(items)

        if feat_fn is not None and items:
            items = HOL.boxtree_whole(items, lib, feat_fn, tau, self.cfg, pool=segs)
        n_final = len(items)

        stats = {'n_split': n_split, 'n_occ': n_occ_in, 'n_cand': n_cand,
                 'n_confirm': n_confirm, 'n_final': n_final,
                 'n_frag': n_frag, 'n_small': n_small, 'n_sem': n_sem}
        return items, stats

    def match_instances_to_gt(self, bboxes_xyxy, gt_boxes, gt_labels):
        """实例 bbox 与 GT 框 IoU 匹配。返回 (is_known list[bool], matched_gt_label list[int])。"""
        n = len(bboxes_xyxy)
        if n == 0:
            return [], []
        if gt_boxes is None or len(gt_boxes) == 0:
            return [False] * n, [-1] * n
        preds = torch.tensor(bboxes_xyxy, dtype=torch.float32, device=self.device)
        gts = gt_boxes.to(self.device).float()
        ious = _iou_pairwise(preds, gts)
        max_iou, best_gt = ious.max(dim=1)
        thr = float(getattr(self.cfg, 'GT_IOU_MATCH_THRESH', 0.5))
        is_known = (max_iou >= thr).tolist()
        matched_labels = []
        for k in range(n):
            matched_labels.append(int(gt_labels[best_gt[k]].item()) if is_known[k] else -1)
        return is_known, matched_labels

    def _route_channels(self, feats, is_known, gt_labels, bg_flags):
        """把一批特征路由到 known/unknown/background 三通道(互斥)。

        - known    : is_known=True 且 GT 标签有效(GT 是硬真值, 不再需要相似度门)
        - background: 提案物体性判为背景的掩码（送背景库，推理时挡掉）
        - unknown  : 自动源 object 候选。TRAIN_HARD_ROUTE_UNKNOWN=True(训练默认)时
                     全部过硬过滤的自动候选直接进未知通道(GT-free 硬路由)；
                     否则走三库 margin 竞争路由(推理期判别装置, 消融/回退用)
        - 其余丢弃(known-dup / amb / 未知库关闭时 task1)
        返回 (known_idx, unknown_idx, bg_idx) 三组本地索引列表。
        """
        n = len(feats)
        bg_enable = bool(getattr(self.cfg, 'BG_PROTO_ENABLE', True))
        known_idx, bg_idx = [], []
        for i in range(n):
            if is_known[i] and gt_labels[i] is not None and int(gt_labels[i]) >= 0:
                known_idx.append(i)
            elif bg_enable and bool(bg_flags[i]):
                bg_idx.append(i)
        unknown_enable = bool(getattr(
            self, '_unknown_enable_active',
            bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE', True))))
        unknown_idx = []
        if not unknown_enable:
            return known_idx, unknown_idx, bg_idx
        auto = [i for i in range(n) if i not in known_idx and i not in bg_idx]
        if not auto:
            return known_idx, unknown_idx, bg_idx
        if bool(getattr(self.cfg, 'TRAIN_HARD_ROUTE_UNKNOWN', True)):
            unknown_idx = auto
            return known_idx, unknown_idx, bg_idx
        afeat = feats[auto]
        k_labels, k_protos = self.prototype_lib.get_known_prototypes()
        u_labels, _ = self.prototype_lib.get_unknown_prototypes()
        zeros = torch.zeros(len(auto), 1, device=feats.device)
        use_mahal = getattr(self.prototype_lib, 'use_mahalanobis', False)
        ks = self.prototype_lib.compute_similarity(afeat, 'known', use_mahalanobis=use_mahal)
        us = self.prototype_lib.compute_similarity(afeat, 'unknown', use_mahalanobis=use_mahal)
        bs = self.prototype_lib.compute_similarity(afeat, 'background', use_mahalanobis=use_mahal)
        cats, _, _ = assign_three(
            ks if ks.size(1) else zeros,
            us if us.size(1) else zeros,
            bs if bs.size(1) else zeros,
            k_labels, u_labels, self.cfg)
        if u_labels is None:
            unknown_idx = [auto[j] for j, c in enumerate(cats) if c != 'known']
        else:
            unknown_idx = [auto[j] for j, c in enumerate(cats) if c == 'unknown']
        return known_idx, unknown_idx, bg_idx

    def _snapshot_push_old(self):
        """任务切换时快照各通道已存在的原型=“上一任务旧原型”(push-away 施力对象)。

        解耦库(GMMPrototypeLibrary)从 known/unknown/background_protos 字典查每个已初始化的
        原型并调用 proto.dispersion() 得到真实 stds(此前 it[3] 恒为 0.0, 使 push 权重全=1);
        旧 PrototypeLibrary 保留原 it[3] 回退读取逻辑。
        """
        lib = self.prototype_lib
        _ch = (('known', 'known_protos'), ('unknown', 'unknown_protos'),
               ('background', 'background_protos'))
        snap = {'known': None, 'unknown': None, 'background': None}
        if bool(getattr(self, 'use_decoupled_proto', False)):
            for ch, dict_name in _ch:
                pdict = getattr(lib, dict_name, None)
                if not pdict:
                    continue
                centers, stds = [], []
                for _lbl, _p in pdict.items():
                    if _p.is_initialized():
                        centers.append(_p.mean.detach().cpu())
                        stds.append(_p.dispersion())
                if centers:
                    c = torch.stack(centers)
                    s = torch.tensor(stds, dtype=torch.float32, device=c.device)
                    snap[ch] = (c, s)
            return snap
        for ch, library in (('known', lib.known_library),
                            ('unknown', lib.unknown_library),
                            ('background', lib.background_library)):
            if library:
                centers = torch.stack([it[1].cpu() for it in library]).detach()
                stds = torch.tensor([it[3] for it in library],
                                    dtype=torch.float32, device=centers.device)
                snap[ch] = (centers, stds)
        return snap

    def _gather_lib_union(self, features, all_is_known, all_gt_labels, all_bg_flags,
                          all_scores=None, all_gt_iou=None,
                          all_bboxes=None, all_image_idx=None):
        if all_scores is None:
            all_scores = [1.0] * len(all_is_known)
        if all_gt_iou is None:
            all_gt_iou = [0.0] * len(all_is_known)
        if self.ddp_world <= 1:
            if all_bboxes is not None:
                return (features, all_is_known, all_gt_labels, all_bg_flags, all_scores,
                        all_gt_iou, all_bboxes, all_image_idx)
            return (features, all_is_known, all_gt_labels, all_bg_flags, all_scores,
                    all_gt_iou)
        import torch.distributed as dist
        dev = features.device
        D = features.size(1)
        local_n = features.size(0)
        n_t = torch.tensor([local_n], dtype=torch.long, device=dev)
        sizes = [torch.zeros(1, dtype=torch.long, device=dev) for _ in range(self.ddp_world)]
        dist.all_gather(sizes, n_t)
        max_n = max(int(s.item()) for s in sizes)

        def _gather_tensor(t, fill=0):
            pad = torch.full((1, max_n), fill, dtype=t.dtype, device=dev)
            pad[0, : local_n] = t
            gathered = [torch.zeros(max_n, dtype=t.dtype, device=dev) for _ in range(self.ddp_world)]
            dist.all_gather(gathered, pad[0])
            return torch.cat([gathered[r][: int(mm.item())] for r, mm in enumerate(sizes)])

        fpad = torch.zeros(max_n, D, device=dev)
        fpad[: local_n] = features
        fg = [torch.zeros(max_n, D, device=dev) for _ in range(self.ddp_world)]
        dist.all_gather(fg, fpad)
        u_feats = torch.cat([fg[r][: int(mm.item())] for r, mm in enumerate(sizes)], dim=0)

        isk = torch.tensor(all_is_known, dtype=torch.long, device=dev)
        u_isk = _gather_tensor(isk, fill=0)
        gtl = torch.tensor([g if g is not None else -1 for g in all_gt_labels],
                           dtype=torch.long, device=dev)
        u_gtl = _gather_tensor(gtl, fill=-1)
        bgf = torch.tensor(all_bg_flags, dtype=torch.long, device=dev)
        u_bgf = _gather_tensor(bgf, fill=0)
        sco = torch.tensor(all_scores, dtype=torch.float32, device=dev)
        u_sco = _gather_tensor(sco, fill=0.0)
        gio = torch.tensor(all_gt_iou, dtype=torch.float32, device=dev)
        u_gio = _gather_tensor(gio, fill=0.0)
        if all_bboxes is not None:
            bpad = torch.zeros((max_n, 4), dtype=torch.float32, device=dev)
            bpad[: local_n] = torch.as_tensor(all_bboxes, dtype=torch.float32, device=dev)
            bg = [torch.zeros((max_n, 4), dtype=torch.float32, device=dev)
                  for _ in range(self.ddp_world)]
            dist.all_gather(bg, bpad)
            u_bbox = torch.cat([bg[r][: int(mm.item())] for r, mm in enumerate(sizes)], dim=0)
            u_imgix = _gather_tensor(
                torch.tensor(all_image_idx, dtype=torch.long, device=dev), fill=-1)
            return (u_feats, u_isk.tolist(), u_gtl.tolist(), u_bgf.tolist(),
                    u_sco.tolist(), u_gio.tolist(), u_bbox, u_imgix)
        return (u_feats, u_isk.tolist(), u_gtl.tolist(), u_bgf.tolist(),
                u_sco.tolist(), u_gio.tolist())

    def _sync_step(self):
        """返回所有 rank 一致的全局步数（供 flush 门控）。"""
        if self.ddp_world <= 1:
            return self.global_step
        import torch.distributed as dist
        t = torch.tensor(self.global_step, dtype=torch.long, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def _img_key_id(self, key):
        """把 image stem 映射为稳定整数(供跨卡保存溯源); 未注册则登记。"""
        if key is None:
            return -1
        if not hasattr(self, '_img_key_map'):
            self._img_key_map = {}
            self._img_key_list = []
        if key not in self._img_key_map:
            self._img_key_map[key] = len(self._img_key_list)
            self._img_key_list.append(key)
        return self._img_key_map[key]

    def _write_records_npz(self, recs, npz_path):
        """把一批 fig4 候选记录(feat/bbox/image_key/...)写成 npz。共用：逐 flush
        即时落盘(中断可复用)与任务末合并 dump。"""
        keys = ['feat', 'bbox', 'image_key', 'gt_iou', 'score', 'conf',
                'true_class', 'cluster', 'step']
        out = {}
        for k in keys:
            try:
                out[k] = np.stack([r[k] for r in recs])
            except Exception:
                out[k] = np.asarray([r[k] for r in recs])
        out['image_key_tbl'] = np.asarray(getattr(self, '_img_key_list', []),
                                          dtype=np.unicode_)
        np.savez(npz_path, **out)
        return len(recs)

    def _encode_features(self, crop_batch, mask_weights, crop_keys, crop_bboxes=None):
        """DINOv2 crop 编码 + 逐图 pooled 缓存(及时落盘 / 跨 epoch-重启复用)。

        仅在池化无可训参数(mask_mean/mean/max)时启用: 此时 backbone 冻结 + 池化
        确定性 => pooled 与 (图像, 提案)1:1 且跨 epoch不变; 投影仍每 step 重算(可训)。
        任何缓存异常/签名不符一律回算(数值等价, 不改变结果)。
        返回 (features[N,proj] L2归一, pooled_all[N,pool_dim], proj_out_all[N,proj]).
        """
        import hashlib
        ext = self.extractor
        N = crop_batch.size(0)
        dev = crop_batch.device
        pooling = str(getattr(self.cfg, 'FEATURE_POOLING', 'mask_mean'))
        cache_dir = str(getattr(self.cfg, 'DINO_FEAT_CACHE_DIR', '') or '')
        cache_ok = bool(cache_dir) and pooling in ('mask_mean', 'mean', 'max')
        fp = (f"{getattr(self.cfg, 'DINOV2_MODEL', '')}|{pooling}|"
              f"{getattr(self.cfg, 'IMAGE_SIZE', 600)}|"
              f"{bool(getattr(ext, 'dual_scale', False))}|"
              f"{getattr(ext, 'pool_dim', '?')}")
        for _k in ('GT_IOU_MATCH_THRESH', 'SAM2_MAX_MASKS', 'SAM2_MIN_MASK_AREA',
                   'SAM2_PART_IN_GT_THRESH', 'SAM2_POINTS_PER_SIDE', 'SAM2_CROP_N_LAYERS',
                   'SAM2_ENABLE_MERGE', 'SAM2_MERGE_SMALL_AREA_RATIO',
                   'SAM2_MERGE_CONTAINMENT_THRESH', 'SAM2_MERGE_MASK_IOU_THRESH',
                   'SAM2_MERGE_MAX_ITERATIONS', 'SAM2_MERGE_MIN_AREA', 'SAM2_MERGE_MAX_MASKS',
                   'SAM2_BG_FILTER_AREA_THRESH', 'SAM2_BG_FILTER_BOUNDARY_THRESH'):
            fp += f"|{getattr(self.cfg, _k, '')}"

        pooled_rows = [None] * N
        groups = {}
        if cache_ok:
            for i, k in enumerate(crop_keys or []):
                if k is None:
                    continue
                groups.setdefault(str(k), []).append(i)

        def _sig(idxs):
            h = hashlib.md5(); h.update(fp.encode('utf-8'))
            if crop_bboxes is not None:
                for i in idxs:
                    h.update(np.asarray(crop_bboxes[i], dtype=np.float64).round().tobytes())
            else:
                for i in idxs:
                    h.update(crop_batch[i].detach().cpu().numpy().tobytes())
            return h.hexdigest()[:16]

        dirty_keys = set()
        if cache_ok:
            for k, idxs in groups.items():
                hit = False
                try:
                    sig = _sig(idxs)
                    p = os.path.join(cache_dir,
                                     f"{hashlib.md5((k + '|' + sig).encode()).hexdigest()[:16]}.npz")
                    if os.path.exists(p):
                        arr = np.load(p)['pooled']
                        if arr.shape[0] == len(idxs):
                            for row, i in zip(arr, idxs):
                                pooled_rows[i] = torch.from_numpy(row.astype(np.float32)).to(dev)
                            hit = True
                except Exception:
                    hit = False
                if not hit:
                    dirty_keys.add(k)

        todo = [i for i in range(N) if pooled_rows[i] is None]
        if todo:
            _ck = max(1, int(getattr(self.cfg, 'FEAT_CHUNK', 64)))
            for _i in range(0, len(todo), _ck):
                _idx = todo[_i:_i + _ck]
                _sel = torch.as_tensor(_idx, device=dev)
                _cb = crop_batch[_sel]
                _mw = mask_weights[_sel] if mask_weights is not None else None
                ext(_cb, mask_weights=_mw)
                _lp = getattr(ext, '_last_pooled', None)
                if _lp is None:
                    continue
                for row, i in zip(_lp, _idx):
                    pooled_rows[i] = row

        _ref = next((pooled_rows[i] for i in range(N)
                     if pooled_rows[i] is not None and pooled_rows[i].dtype != torch.float32),
                    None)
        _dt = _ref.dtype if _ref is not None else torch.float32
        pooled_all = torch.stack([pooled_rows[i].to(_dt) for i in range(N)], 0)

        if cache_ok:
            for k in dirty_keys:
                idxs = groups.get(k, [])
                if not idxs:
                    continue
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    sig = _sig(idxs)
                    arr = torch.stack([pooled_rows[i] for i in idxs], 0).detach().cpu().numpy()
                    p = os.path.join(cache_dir,
                                     f"{hashlib.md5((k + '|' + sig).encode()).hexdigest()[:16]}.npz")
                    np.savez_compressed(p, pooled=arr.astype(np.float32))
                except Exception as _e:
                    print(f"[DINO-Cache-WARN] {_e}", flush=True)

        proj_out = (ext.projector(pooled_all)
                    if getattr(ext, 'projector', None) is not None else pooled_all)
        features = F.normalize(proj_out, p=2, dim=1)
        return features, pooled_all, proj_out

    def dump_unknown_cands(self, dirpath):

        recs = getattr(self, '_save_unknown_records', [])
        if not recs:
            return False
        os.makedirs(dirpath, exist_ok=True)
        npz_path = os.path.join(dirpath, 'unknown_cands.npz')
        n = self._write_records_npz(recs, npz_path)
        self._save_unknown_records = []
        print(f"[UNKNOWN-SAVE] dumped {n} cands -> {npz_path}", flush=True)
        return True

    def forward(self, images, gt_boxes=None, gt_labels=None, task_id=1, epoch=0,
                image_keys=None):
        """images: [B,3,H,W] 0-1; gt_boxes/gt_labels: list[B] (可含空)。

        image_keys: list[B] 图像标识，提供时 SAM2 掩码走磁盘缓存（跨 epoch/重启复用）。
        """
        self.global_step += 1
        images = images.to(self.device)
        B = images.size(0)
        self._save_unk = bool(getattr(self.cfg, 'UNKNOWN_SAVE_ENABLE', True)) and (
            task_id == int(getattr(self.cfg, 'UNKNOWN_SAVE_TASK', 2)))
        if self._save_unk and not hasattr(self, '_save_unknown_records'):
            self._save_unknown_records = []
        stats = {'n_instances': 0, 'n_known_gt': 0, 'n_unknown_inst': 0, 'n_part_dropped': 0,
                 'n_known_src': 0, 'n_auto_src': 0, 'n_bg_src': 0, 'n_unknown_src': 0,
                 'dedup': 0}
        all_crops, all_bboxes, all_is_known, all_gt_labels, all_bg_flags = [], [], [], [], []
        all_crop_keys = []
        all_image_key_idx = [] if self._save_unk else None
        all_gt_iou = []
        all_instances_seg, all_scores = [], []
        all_obj_labels = []
        all_tn_feats = []
        pending_tn = []
        obj_only_auto = ((task_id == 1)
                         and bool(getattr(self.cfg, 'OBJ_AUTO_TASK1_ENABLE', False))
                         and not bool(getattr(self.cfg, 'SAM2_AUTO_TASK1_ENABLE', False)))
        self._unknown_enable_active = (
            bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE', True))
            and (task_id > 1 or bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE_TASK1', True)))
        )
        auto_enable = ((task_id > 1)
                       or bool(getattr(self.cfg, 'SAM2_AUTO_TASK1_ENABLE', False))
                       or obj_only_auto)

        for b in range(B):
            img_np = self._denorm_to_uint8(images[b])
            key = image_keys[b] if image_keys is not None else None
            t_gt = gt_boxes[b] if (gt_boxes and b < len(gt_boxes)) else None
            t_gt = t_gt.to(self.device) if t_gt is not None and t_gt.numel() else None
            t_lbl = gt_labels[b] if (gt_labels and b < len(gt_labels)) else None
            if t_lbl is not None:
                t_lbl = torch.as_tensor(t_lbl, dtype=torch.long, device=self.device)
            instances, inst_known, inst_labels, n_part_dropped = self.extract_instances(
                img_np, key=key, gt_boxes=t_gt, gt_labels=t_lbl, auto_enable=auto_enable)
            n_auto_start = int(sum(inst_known))
            n_auto_end = len(instances)
            stats['n_part_dropped'] += int(n_part_dropped)
            H_img, W_img = img_np.shape[:2]
            gt_np = None
            if t_gt is not None:
                gt_np = t_gt.detach().cpu().numpy().astype(np.float32).reshape(-1, 4)
            if not instances:
                continue
            edge_off = len(instances)
            crops = [i[0] for i in instances]
            bboxes = [i[1] for i in instances]
            segs = [i[2] for i in instances]
            scores = [float(i[3]) for i in instances]
            if (self.thingness_enable and task_id in self.thingness_tasks
                    and self.thingness_prior is not None):
                pending_tn.append((img_np, segs, bboxes))
            is_known = list(inst_known)
            matched = [lbl if lbl is not None else -1 for lbl in inst_labels]
            all_crops.extend(crops)
            all_bboxes.extend(bboxes)
            all_crop_keys.extend([key] * len(instances))
            all_instances_seg.extend(segs)
            all_scores.extend(scores)
            all_is_known.extend(is_known)
            all_gt_labels.extend(matched)
            if self._save_unk:
                all_image_key_idx.extend([self._img_key_id(key)] * len(instances))
            if gt_np is not None and len(gt_np):
                _iou_list = []
                for _j in range(len(instances)):
                    _bb = np.asarray(bboxes[_j], dtype=np.float32).reshape(-1)[:4]
                    _x1 = np.maximum(gt_np[:, 0], _bb[0]); _y1 = np.maximum(gt_np[:, 1], _bb[1])
                    _x2 = np.minimum(gt_np[:, 2], _bb[2]); _y2 = np.minimum(gt_np[:, 3], _bb[3])
                    _w = np.clip(_x2 - _x1, 0, None); _h = np.clip(_y2 - _y1, 0, None)
                    _inter = _w * _h
                    _area = max(float((_bb[2]-_bb[0])*(_bb[3]-_bb[1])), 1e-6)
                    _areag = np.clip((gt_np[:, 2]-gt_np[:, 0])*(gt_np[:, 3]-gt_np[:, 1]),
                                     1e-6, None)
                    _iou_list.append(float((_inter / (_area + _areag - _inter + 1e-6)).max()))
                all_gt_iou.extend(_iou_list)
            else:
                all_gt_iou.extend([0.0] * len(instances))
            stats['n_instances'] += len(instances)
            stats['n_known_gt'] += int(sum(is_known))
            stats['n_unknown_inst'] += int(len(instances) - sum(is_known))
            n_known_img = int(sum(inst_known))
            stats['n_known_src'] += n_known_img
            stats['n_auto_src'] += int(edge_off - n_known_img)
            stats['n_bg_src'] += int(len(instances) - edge_off)
            stats['n_unknown_src'] += int(len(instances) - n_known_img)

            for idx, (bbox, isk) in enumerate(zip(bboxes, is_known)):
                if idx >= edge_off:
                    all_bg_flags.append(True)
                    all_obj_labels.append(0)
                elif isk:
                    all_bg_flags.append(False)
                    all_obj_labels.append(1 if matched[idx] >= 0 else -1)
                else:
                    all_bg_flags.append(False)
                    all_obj_labels.append(obj_label_from_iou(bbox, gt_np))

        if pending_tn:
            if self.thingness_mlp:
                for p_img, p_segs, p_bboxes in pending_tn:
                    all_tn_feats.extend(self._thingness_dual_feats(p_img, p_segs, p_bboxes))
            else:
                all_tn_feats.extend(self._thingness_pool_feats_batch(
                    [p[0] for p in pending_tn], [p[1] for p in pending_tn]))

        if not all_crops:
            features = torch.zeros(0, self.cfg.PROJECTION_DIM, device=self.device)
            stats['N'] = 0
        else:
            crop_batch = torch.stack([self._resize_and_normalize(c).to(self.device) for c in all_crops])
            mask_weights = None
            if (all_instances_seg is not None
                    and bool(getattr(self.cfg, 'MASK_WEIGHTED_ATTN', True))):
                mask_weights = self._compute_patch_mask_weights(
                    all_instances_seg, all_bboxes, self.extractor.backbone.patch_size)
            features, pooled_all, proj_out_all = self._encode_features(
                crop_batch, mask_weights, all_crop_keys, all_bboxes)
            self.extractor._last_pooled = pooled_all
            self.extractor._last_proj_out = proj_out_all
            stats['N'] = crop_batch.size(0)

        if task_id != self._last_task_id:
            if hasattr(self.prototype_lib, 'reset_unknown_accumulation'):
                self.prototype_lib.reset_unknown_accumulation(task_id)
            self._push_old = self._snapshot_push_old()
            self._last_task_id = task_id

        dev = features.device
        zero = torch.tensor(0.0, device=dev)
        pl = self.prototype_lib

        gstep = self._sync_step()
        stats['gstep'] = gstep

        obj_loss, obj_scores = zero, None
        if self.obj_head_enable and features.size(0) > 0:
            pooled = getattr(self.extractor, '_last_pooled', None)
            if pooled is not None and pooled.size(0) == features.size(0):
                logits = self.obj_head(pooled)
                obj_scores = torch.sigmoid(logits)
                self._obj_steps += 1
                _ow = min(1.0, float(self._obj_steps) / max(1, int(getattr(self.cfg, 'OBJ_WARMUP_STEPS', 500))))
                obj_loss = (float(getattr(self.cfg, 'LAMBDA_OBJ', 0.3)) * _ow
                            * objectness_loss(
                                logits, all_obj_labels,
                                pos_weight=float(getattr(self.cfg, 'OBJ_POS_WEIGHT', 5.0)),
                                neg_pos_ratio=float(getattr(self.cfg, 'OBJ_NEG_POS_RATIO', 4.0)),
                                hard_neg=bool(getattr(self.cfg, 'OBJ_HARD_NEG', True))))
                if self._obj_steps >= int(getattr(self.cfg, 'OBJ_WARMUP_STEPS', 500)):
                    tau = float(getattr(self.cfg, 'OBJ_TAU', 0.3))
                    sc = obj_scores.detach().cpu().tolist()
                    _tn_tau = float(getattr(self.cfg, 'THINGNESS_TAU', 0.0))
                    tn_l = None
                    if (self.thingness_enable and task_id in self.thingness_tasks
                            and self.thingness_prior is not None):
                        with torch.no_grad():
                            if (len(all_tn_feats) == features.size(0)
                                    and len(all_tn_feats) > 0):
                                _tnpool = torch.as_tensor(
                                    np.stack(all_tn_feats), dtype=torch.float32,
                                    device=self.device)
                                _tn = self.thingness_prior(_tnpool)
                            elif not self.thingness_mlp:
                                _tn = self.thingness_prior(pooled)
                            else:
                                _tn = None
                        tn_l = _tn.detach().cpu().tolist()
                    _n_routed_bg = 0
                    _n_obj_unknown = 0
                    for i in range(features.size(0)):
                        if all_is_known[i]:
                            continue
                        if tn_l is not None:
                            if float(tn_l[i]) < _tn_tau:
                                all_bg_flags[i] = True
                                _n_routed_bg += 1
                            else:
                                _n_obj_unknown += 1
                        else:
                            if float(sc[i]) < tau:
                                all_bg_flags[i] = True
                                _n_routed_bg += 1
                            else:
                                _n_obj_unknown += 1
                    stats['n_obj_unknown'] = stats.get('n_obj_unknown', 0) + _n_obj_unknown
                    stats['n_routed_bg'] = stats.get('n_routed_bg', 0) + _n_routed_bg
                stats['obj_pos'] = int(sum(1 for v in all_obj_labels if v == 1))
                stats['obj_neg'] = int(sum(1 for v in all_obj_labels if v == 0))

        known_idx, unknown_idx, bg_idx = self._route_channels(
            features, all_is_known, all_gt_labels, all_bg_flags)
        self.stats_assigned = {
            'known': len(known_idx), 'unknown': len(unknown_idx),
            'background': len(bg_idx),
            'noise': len(all_is_known) - len(known_idx) - len(unknown_idx) - len(bg_idx),
        }

        sync_every = int(getattr(self.cfg, 'SYNC_EVERY_N_STEPS', 0))
        if sync_every > 0 and gstep % sync_every != 0:
            if self._save_unk:
                u_feats, u_isk, u_gtl, u_bgf, u_scores, u_gt_iou, u_bbox, u_imgix = (
                    features.detach(), all_is_known, all_gt_labels, all_bg_flags,
                    all_scores, all_gt_iou, all_bboxes, all_image_key_idx)
            else:
                u_feats, u_isk, u_gtl, u_bgf, u_scores, u_gt_iou = (
                    features.detach(), all_is_known, all_gt_labels, all_bg_flags,
                    all_scores, all_gt_iou)
        else:
            if self._save_unk:
                u_feats, u_isk, u_gtl, u_bgf, u_scores, u_gt_iou, u_bbox, u_imgix = (
                    self._gather_lib_union(
                        features.detach(), all_is_known, all_gt_labels, all_bg_flags,
                        all_scores, all_gt_iou, all_bboxes, all_image_key_idx))
            else:
                u_feats, u_isk, u_gtl, u_bgf, u_scores, u_gt_iou = self._gather_lib_union(
                    features.detach(), all_is_known, all_gt_labels, all_bg_flags,
                    all_scores, all_gt_iou)
        _dd = str(getattr(self.cfg, 'DUMP_FEATS_DIR', ''))
        if _dd:
            try:
                import os as _dos
                import numpy as _dnp
                _dos.makedirs(_dd, exist_ok=True)
                _tag = str(getattr(self.cfg, 'DUMP_FEATS_TAG', 'x'))
                _dnp.savez(_dos.path.join(_dd, f'{_tag}_{int(gstep):06d}.npz'),
                           f=u_feats.detach().float().cpu().numpy(),
                           y=_dnp.asarray(u_gtl, dtype=_dnp.int64),
                           k=_dnp.asarray(u_isk, dtype=_dnp.int64))
            except Exception as _e:
                print('[DUMP] fail', _e, flush=True)

        u_known_idx, u_unknown_idx, u_bg_idx = self._route_channels(
            u_feats, u_isk, u_gtl, u_bgf)

        _acc = getattr(self, '_u_route_acc', None)
        if _acc is None:
            _acc = self._u_route_acc = {'in': 0, 'known': 0, 'unk': 0, 'bg': 0,
                                        'drop_min': 0, 'drop_gt': 0, 'drop_bg': 0,
                                        'drop_conf': 0, 'drop_dup': 0}
        _acc['in'] += int(len(u_feats))
        _acc['known'] += int(len(u_known_idx))
        _acc['unk'] += int(len(u_unknown_idx))
        _acc['bg'] += int(len(u_bg_idx))

        qmin = float(getattr(self.cfg, 'KNOWN_BUFFER_QUALITY_MIN', 0.85))
        if not self.use_decoupled_proto:
            for i in u_known_idx:
                if u_scores[i] >= qmin:
                    pl.known_buffer[int(u_gtl[i])].append(u_feats[i].detach().cpu())
        if bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE', True)):
            _min_sc = float(getattr(self.cfg, 'UNKNOWN_BUFFER_MIN_SCORE', 0.5))
            _dup_sc = float(getattr(self.cfg, 'UNKNOWN_BUFFER_DEDUP_SIM', 0.98))
            _max_buf = int(getattr(self.cfg, 'UNKNOWN_BUFFER_MAX', 1024))
            if not hasattr(pl, 'unknown_score_buffer'):
                pl.unknown_score_buffer = []
            if not hasattr(pl, 'unknown_conf_buffer'):
                pl.unknown_conf_buffer = []
            if self._save_unk:
                if not hasattr(pl, 'unknown_bbox_buffer'):
                    pl.unknown_bbox_buffer = []
                if not hasattr(pl, 'unknown_img_buffer'):
                    pl.unknown_img_buffer = []
                if not hasattr(pl, 'unknown_giou_buffer'):
                    pl.unknown_giou_buffer = []
                if not hasattr(pl, 'unknown_gtl_buffer'):
                    pl.unknown_gtl_buffer = []
            if hasattr(self.extractor, 'aux_classifier'):
                with torch.no_grad():
                    _conf_all = self.extractor.aux_classifier(
                        u_feats.detach()).softmax(dim=1).max(dim=1).values
            else:
                _conf_all = torch.zeros(len(u_feats), device=dev)
            _bg_best_vals = None
            if bool(getattr(self.cfg, 'UNKNOWN_BUFFER_BG_GATE', True)) and len(u_feats):
                _bgS = pl.compute_similarity(u_feats.detach(), 'background')
                if _bgS.size(1):
                    _bg_best_vals = _bgS.max(dim=1).values
            _n_owner_gt = 0
            _n_owner_bg = 0
            for i in u_unknown_idx:
                if i >= len(u_scores) or float(u_scores[i]) < _min_sc:
                    _acc['drop_min'] += 1
                    continue
                _gt_gate = bool(getattr(self.cfg, 'UNKNOWN_BUFFER_GT_GATE', False))
                _gt_iou_th = float(getattr(self.cfg, 'UNKNOWN_BUFFER_MAX_GT_IOU', 0.5))
                if (_gt_gate and _gt_iou_th > 0 and i < len(u_gt_iou)
                        and float(u_gt_iou[i]) >= _gt_iou_th):
                    _n_owner_gt += 1
                    _acc['drop_gt'] += 1
                    continue
                _bg_sim_th = float(getattr(self.cfg, 'UNKNOWN_BUFFER_BG_SIM', 0.85))
                if (_bg_sim_th > 0 and _bg_best_vals is not None
                        and float(_bg_best_vals[i]) >= _bg_sim_th):
                    _n_owner_bg += 1
                    _acc['drop_bg'] += 1
                    continue
                _max_conf = float(getattr(self.cfg, 'UNKNOWN_BUFFER_MAX_CONF', 0.30))
                if _max_conf > 0 and float(_conf_all[i]) > _max_conf:
                    _acc['drop_conf'] += 1
                    continue
                f = u_feats[i].detach().cpu()
                _dup_en = bool(getattr(self.cfg, 'UNKNOWN_BUFFER_DEDUP_ENABLE', False))
                if _dup_en and pl.unknown_buffer:
                    buf = F.normalize(torch.stack(pl.unknown_buffer), p=2, dim=1)
                    if float((F.normalize(f, p=2, dim=0).unsqueeze(0) @ buf.T).max()) > _dup_sc:
                        _acc['drop_dup'] += 1
                        continue
                pl.unknown_buffer.append(f)
                pl.unknown_score_buffer.append(float(u_scores[i]))
                pl.unknown_conf_buffer.append(float(_conf_all[i]))
                if self._save_unk:
                    pl.unknown_bbox_buffer.append(
                        np.asarray(u_bbox[i], dtype=np.float32).reshape(4))
                    pl.unknown_img_buffer.append(int(u_imgix[i]))
                    pl.unknown_giou_buffer.append(
                        float(u_gt_iou[i]) if i < len(u_gt_iou) else 0.0)
                    pl.unknown_gtl_buffer.append(
                        int(u_gtl[i]) if i < len(u_gtl) else -1)
                if len(pl.unknown_buffer) > _max_buf:
                    del pl.unknown_buffer[0]
                    del pl.unknown_score_buffer[0]
                    del pl.unknown_conf_buffer[0]
                    if self._save_unk:
                        del pl.unknown_bbox_buffer[0]
                        del pl.unknown_img_buffer[0]
                        del pl.unknown_giou_buffer[0]
                        del pl.unknown_gtl_buffer[0]
            stats['u_owner_gt'] = stats.get('u_owner_gt', 0) + _n_owner_gt
            stats['u_owner_bg'] = stats.get('u_owner_bg', 0) + _n_owner_bg
        if bool(getattr(self.cfg, 'BG_PROTO_ENABLE', True)) and u_bg_idx:
            max_buf = int(getattr(self.cfg, 'BG_BUFFER_MAX', 2048))
            self.bg_buffer.extend(u_feats[u_bg_idx].detach().cpu().unbind(0))
            if len(self.bg_buffer) > max_buf:
                del self.bg_buffer[: len(self.bg_buffer) - max_buf]
            if len(self.bg_buffer) >= int(getattr(self.cfg, 'BG_PROTO_WARMUP', 100)):
                stack = torch.stack(self.bg_buffer).to(dev)
                self.bg_proto = F.normalize(stack.mean(dim=0), p=2, dim=0).detach()

        def _push(ch, feats):
            old = self._push_old.get(ch)
            if old is None or feats is None or len(feats) < 2:
                return zero
            protos, stds = old
            return self.loss_fn.push_away_loss(feats, protos, stds)

        supcon_loss, kbg_loss, ortho_loss, mmd_k, consistency_loss, cls_loss, aux_cls_loss, qp_loss, pull_toward_loss, proto_feat_align_loss, mmd_preserve_loss, inv_push_loss, conflict_push_loss = zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero
        uk_sep_loss = zero
        uproto_loss = zero
        known_feats = features[known_idx] if known_idx else None
        if known_feats is not None and len(known_feats) >= 2:
            lbls = [int(l) for l in (all_gt_labels[i] for i in known_idx) if l is not None]
            if len(lbls) == len(known_feats):
                lbls_t = torch.tensor(lbls, dtype=torch.long, device=dev)
                class_weights = None
                if bool(getattr(self.cfg, 'USE_CLASS_BALANCE', False)):
                    _ema = float(getattr(self.cfg, 'CLASS_BALANCE_EMA', 0.99))
                    for _c in torch.unique(lbls_t):
                        _ci = int(_c)
                        if _ci < self.num_known_classes:
                            _cnt = float((lbls_t == _c).sum())
                            self.class_count_ema[_ci] = _ema * self.class_count_ema[_ci] + (1 - _ema) * _cnt
                    _power = float(getattr(self.cfg, 'CLASS_BALANCE_POWER', 0.5))
                    class_weights = (1.0 / self.class_count_ema.clamp(min=1.0)).pow(_power)
                    class_weights = class_weights / class_weights.mean().clamp(min=1e-6)

                cw_full = None
                if bool(getattr(self.cfg, 'USE_CLASS_BALANCE', False)):
                    _n = int(getattr(self.cfg, 'AUX_NUM_CLASSES', 20))
                    cw_full = torch.ones(_n, device=dev)
                    _k = min(int(self.num_known_classes), _n)
                    cw_full[:_k] = (1.0 / self.class_count_ema[:_k].clamp(min=1.0)).pow(
                        float(getattr(self.cfg, 'CLASS_BALANCE_POWER', 0.5)))
                    cw_full[:_k] = cw_full[:_k] / cw_full[:_k].mean().clamp(min=1e-6)

                supcon_loss = self.loss_fn.supervised_contrastive_loss(known_feats, lbls_t, class_weights=class_weights)

                cls_loss = zero
                if (float(getattr(self.cfg, 'LAMBDA_CLS', 0.0)) > 0
                        and len(pl.known_protos) > 0):
                    k_labels, k_sim = pl.compute_similarity_with_labels(known_feats, 'known')
                    if k_sim.shape[1] >= 2:
                        label_to_idx = {int(l): i for i, l in enumerate(k_labels)}
                        valid_mask = [int(l) in label_to_idx for l in lbls]
                        if sum(valid_mask) >= 2:
                            valid_feats_sim = k_sim[valid_mask]
                            valid_target = torch.tensor([label_to_idx[int(l)] for l, m in zip(lbls, valid_mask) if m],
                                                        dtype=torch.long, device=dev)
                            cls_temp = float(getattr(self.cfg, 'CLS_TEMPERATURE', 0.1))
                            _w = None
                            if cw_full is not None:
                                _w = torch.stack([cw_full[int(l)] for l in k_labels]).to(dev)
                            cls_loss = torch.nn.functional.cross_entropy(
                                valid_feats_sim / cls_temp, valid_target, weight=_w)

                if (float(getattr(self.cfg, 'LAMBDA_AUX_CLS', 0.0)) > 0
                        and hasattr(self.extractor, 'aux_classifier')
                        and hasattr(self.extractor, '_last_proj_out')
                        and self.extractor._last_proj_out is not None):
                    proj_out = self.extractor._last_proj_out[known_idx]
                    if proj_out.shape[0] == len(lbls_t):
                        aux_logits = self.extractor.aux_classifier(proj_out)
                        _w = None
                        if cw_full is not None and aux_logits.shape[1] == cw_full.numel():
                            _w = cw_full.to(aux_logits.device)
                        aux_cls_loss = torch.nn.functional.cross_entropy(aux_logits, lbls_t, weight=_w)
                if self.use_decoupled_proto and len(pl.known_protos) > 0:
                    consistency_loss = pl.consistency_loss(known_feats, lbls)

                protos_tensor = proto_labels_tensor = None
                if len(pl.known_protos) >= 2:
                    all_proto_means = []
                    all_proto_labels = []
                    for proto_lbl, proto in pl.known_protos.items():
                        if proto.is_initialized():
                            all_proto_means.append(proto.mean.detach())
                            all_proto_labels.append(proto_lbl)
                    if len(all_proto_means) >= 2:
                        protos_tensor = torch.stack(all_proto_means).to(dev)
                        proto_labels_tensor = torch.tensor(all_proto_labels, dtype=torch.long, device=dev)
                if (float(getattr(self.cfg, 'LAMBDA_QP_CONTRAST', 0.0)) > 0
                        and protos_tensor is not None):
                    qp_loss = self.loss_fn.query_prototype_contrastive_loss(
                        known_feats, lbls_t, protos_tensor, proto_labels_tensor)
                if (float(getattr(self.cfg, 'LAMBDA_PULL_TOWARD', 0.0)) > 0
                        and protos_tensor is not None):
                    pull_toward_loss = self.loss_fn.pull_toward_loss(
                        known_feats, lbls_t, protos_tensor, proto_labels_tensor)
                if (float(getattr(self.cfg, 'LAMBDA_PROTO_FEAT_ALIGN', 0.0)) > 0
                        and protos_tensor is not None):
                    proto_feat_align_loss = self.loss_fn.prototype_feature_alignment_loss(
                        known_feats, lbls_t, protos_tensor, proto_labels_tensor)
                if float(getattr(self.cfg, 'LAMBDA_MMD_PRESERVE', 0.0)) > 0:
                    mmd_preserve_loss = self.loss_fn.mmd_cluster_preserve_loss(
                        known_feats, lbls_t, pl)
                if float(getattr(self.cfg, 'LAMBDA_INV_PUSH_AWAY', 0.0)) > 0:
                    inv_push_loss = self.loss_fn.inverse_variance_push_away_loss(
                        known_feats, lbls_t, pl)
                if (float(getattr(self.cfg, 'LAMBDA_CONFLICT_PUSH', 0.0)) > 0
                        and len(pl.known_protos) >= 2):
                    conflict_push_loss = self.loss_fn.conflict_push_loss(
                        known_feats, lbls_t, pl)
                if (bool(getattr(self.cfg, 'KNOWN_BG_CONTRAST', True))
                        and bg_idx and len(bg_idx) >= 1):
                    kbg_loss = self.loss_fn.known_negative_contrastive_loss(
                        known_feats, lbls_t, features[bg_idx])
                if float(getattr(self.cfg, 'LAMBDA_ORTHO', 0.0)) > 0:
                    ortho_loss = self.loss_fn.prototype_orthogonality_loss(
                        known_feats, lbls_t)
        old_supp = pl.get_support_samples(dev, channel='known')
        if old_supp is not None and known_feats is not None and len(known_feats) >= 2:
            mmd_k = self.loss_fn.mmd_loss(old_supp, known_feats)

        pc_u, mmd_u = zero, zero
        unknown_feats = features[unknown_idx] if unknown_idx else None
        if unknown_feats is not None and len(unknown_feats) >= 2:
            pc_u = self.loss_fn.pseudo_contrastive_loss(unknown_feats)
            _k_labels_sep, _k_protos_sep = pl.get_known_prototypes()
            if (_k_protos_sep is not None and len(_k_protos_sep) >= 1
                    and float(getattr(self.cfg, 'LAMBDA_UK_SEP', 0.0)) > 0):
                _sep_w = min(1.0, float(gstep) / max(
                    1, int(getattr(self.cfg, 'UK_SEP_WARMUP', 300))))
                uk_sep_loss = (_sep_w * self.loss_fn.unknown_known_separation_loss(
                    unknown_feats, _k_protos_sep,
                    tau=float(getattr(self.cfg, 'UK_SEP_TAU', 0.85))))
            _u_labels_proto, _u_protos_proto = pl.get_unknown_prototypes()
            if (_u_protos_proto is not None and len(_u_protos_proto) >= 1
                    and float(getattr(self.cfg, 'LAMBDA_UPROTO', 0.0)) > 0):
                _up_w = min(1.0, float(gstep) / max(
                    1, int(getattr(self.cfg, 'UPROTO_WARMUP', 500))))
                uproto_loss = (_up_w * self.loss_fn.unknown_prototype_contrastive_loss(
                    unknown_feats, _u_protos_proto, _k_protos_sep,
                    tau=float(getattr(self.cfg, 'UPROTO_TAU', 0.10)),
                    min_sim=float(getattr(self.cfg, 'UPROTO_MIN_SIM', 0.50))))
        old_u_supp = pl.get_support_samples(dev, channel='unknown')
        if old_u_supp is not None and unknown_feats is not None and len(unknown_feats) >= 2:
            mmd_u = self.loss_fn.mmd_loss(old_u_supp, unknown_feats)

        pc_b, mmd_b = zero, zero
        bg_feats = features[bg_idx] if bg_idx else None
        if bg_feats is not None and len(bg_feats) >= 2:
            pc_b = self.loss_fn.pseudo_contrastive_loss(bg_feats)
        old_b_supp = pl.get_support_samples(dev, channel='background')
        if old_b_supp is not None and bg_feats is not None and len(bg_feats) >= 2:
            mmd_b = self.loss_fn.mmd_loss(old_b_supp, bg_feats)

        push_loss = (_push('known', known_feats)
                     + _push('unknown', unknown_feats)
                     + _push('background', bg_feats))

        att_ent_loss = zero
        if float(getattr(self.cfg, 'LAMBDA_ATT_ENT', 0.0)) > 0:
            _attn = getattr(self.extractor, 'last_attn', None)
            if _attn is not None:
                _ent = self.loss_fn.attention_entropy_loss(_attn)
                if _ent is not None:
                    att_ent_loss = _ent

        _cpw = min(1.0, float(gstep) / max(1, int(getattr(self.cfg, 'CONFLICT_WARMUP_STEPS', 1000))))
        conflict_push_eff = _cpw * float(getattr(self.cfg, 'LAMBDA_CONFLICT_PUSH', 0.0)) * conflict_push_loss

        total = ((float(getattr(self.cfg, 'LAMBDA_SUPCON', 1.0)) * supcon_loss
                 if float(getattr(self.cfg, 'LAMBDA_SUPCON', 1.0)) > 0 else zero)
                 + float(getattr(self.cfg,'LAMBDA_KBG',1.0))*kbg_loss + pc_u
                 + float(getattr(self.cfg, 'LAMBDA_PC_BG', 1.0)) * pc_b
                 + float(getattr(self.cfg, 'LAMBDA_ORTHO', 0.0)) * ortho_loss
                 + float(getattr(self.cfg, 'LAMBDA_ATT_ENT', 0.0)) * att_ent_loss
                 + float(getattr(self.cfg, 'LAMBDA_PUSH', 2.0)) * push_loss
                 + float(getattr(self.cfg, 'LAMBDA_CLS', 0.0)) * cls_loss
                 + float(getattr(self.cfg, 'LAMBDA_AUX_CLS', 0.0)) * aux_cls_loss
                 + float(getattr(self.cfg, 'LAMBDA_PRESERVE', 0.5)) * (mmd_k + mmd_u + mmd_b)
                 + float(getattr(self.cfg, 'LAMBDA_CONSISTENCY', 1.0)) * consistency_loss
                 + float(getattr(self.cfg, 'LAMBDA_QP_CONTRAST', 0.0)) * qp_loss
                 + float(getattr(self.cfg, 'LAMBDA_PULL_TOWARD', 0.0)) * pull_toward_loss
                 + float(getattr(self.cfg, 'LAMBDA_PROTO_FEAT_ALIGN', 0.0)) * proto_feat_align_loss
                 + float(getattr(self.cfg, 'LAMBDA_MMD_PRESERVE', 0.0)) * mmd_preserve_loss
                 + float(getattr(self.cfg, 'LAMBDA_INV_PUSH_AWAY', 0.0)) * inv_push_loss
                 + float(getattr(self.cfg, 'LAMBDA_UK_SEP', 0.0)) * uk_sep_loss
                 + float(getattr(self.cfg, 'LAMBDA_UPROTO', 0.0)) * uproto_loss
                 + obj_loss
                 + conflict_push_eff)
        if not total.requires_grad:
            _zero_src = next(iter(self.extractor.projector.parameters())) * 0.0
            total = total + _zero_src

        if self.use_decoupled_proto:
            pl.attract_step = float(getattr(self.cfg, 'PROTO_ATTRACT_STEP', 0.02))
            pl.soft_assignment_warmup_steps = int(getattr(self.cfg, 'SOFT_ASSIGNMENT_WARMUP_STEPS', 200))

            from collections import defaultdict
            class_feats_dict = defaultdict(list)
            _gt_qmin = float(getattr(self.cfg, 'KNOWN_GT_QUALITY_MIN', 0.5))
            _gt_direct = [i for i in u_known_idx
                          if i < len(u_gtl) and int(u_gtl[i]) >= 0
                          and float(u_scores[i]) >= _gt_qmin]
            for i in _gt_direct:
                class_feats_dict[int(u_gtl[i])].append(u_feats[i].detach())
            stats['n_known_direct'] = stats.get('n_known_direct', 0) + len(_gt_direct)
            _nk = [i for i in u_known_idx
                   if i < len(u_gtl) and int(u_gtl[i]) >= 20]
            _nd = [i for i in _gt_direct if int(u_gtl[i]) >= 20]
            stats['n_new_knownidx'] = stats.get('n_new_knownidx', 0) + len(_nk)
            stats['n_new_direct'] = stats.get('n_new_direct', 0) + len(_nd)
            _cand = [i for i in u_known_idx
                     if i not in set(_gt_direct) and u_scores[i] >= qmin]
            _boot_idx = [i for i in _cand
                         if not (int(u_gtl[i]) in pl.known_protos
                                 and pl.known_protos[int(u_gtl[i])].is_initialized())]
            if _boot_idx:
                for i in _boot_idx:
                    cls_id = int(u_gtl[i])
                    class_feats_dict[cls_id].append(u_feats[i].detach())
            _cand = [i for i in _cand if i not in _boot_idx]
            if _cand and bool(getattr(self.cfg, 'KNOWN_SCORE_GATE', True)):
                _cf = torch.stack([u_feats[i].detach() for i in _cand])
                _k_lab, _ = pl.get_known_prototypes()
                _k_cnt = len(_k_lab) if _k_lab is not None else 0
                if _k_cnt >= 2 and gstep >= int(getattr(self.cfg, 'KNOWN_SCORE_WARMUP', 200)):
                    _ks = pl.compute_similarity(_cf, 'known').max(dim=1).values
                    _us = pl.compute_similarity(_cf, 'unknown')
                    _bs = pl.compute_similarity(_cf, 'background')
                    _u_best = _us.max(dim=1).values if _us.size(1) else torch.zeros(len(_cf), device=dev)
                    _b_best = _bs.max(dim=1).values if _bs.size(1) else torch.zeros(len(_cf), device=dev)
                    _tau = float(getattr(self.cfg, 'KNOWN_SCORE_TAU', 0.3))
                    _mg = float(getattr(self.cfg, 'KNOWN_SCORE_MARGIN', 0.1))
                    _keep = (_ks >= _tau) & (_ks - torch.maximum(_u_best, _b_best) >= _mg)
                    _cand = [_cand[j] for j in range(len(_cand)) if bool(_keep[j])]
            for i in _cand:
                cls_id = int(u_gtl[i])
                class_feats_dict[cls_id].append(u_feats[i].detach())
            for cls_id, feats_list in class_feats_dict.items():
                if len(feats_list) >= 1:
                    feats_tensor = torch.stack(feats_list)
                    labels_list = [cls_id] * len(feats_list)
                    pl.update_known_em(feats_tensor, labels_list, global_step=gstep)
            _ncnt = [int(getattr(v, 'count', 0)) for k, v in pl.known_protos.items()
                     if int(k) >= 20 and v.is_initialized()]
            stats['n_new_cnt'] = min(_ncnt) if _ncnt else -1
            stats['n_new_sum'] = sum(_ncnt)
            stats['n_new_gt5'] = sum(1 for c in _ncnt if c > 5)

            flush_interval = int(getattr(self.cfg, 'FLUSH_KNOWN_INTERVAL', 50))
            if (bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE', True))
                    and pl.unknown_buffer
                    and gstep % flush_interval == 0):
                print(f"[FlushDbg] decoupled-branch gstep={gstep} ubuf={len(pl.unknown_buffer)}", flush=True)
                feats_t = torch.stack(pl.unknown_buffer).to(dev)
                _scores_all = torch.tensor(
                    pl.unknown_score_buffer, dtype=torch.float32, device=dev)
                if _scores_all.numel() != feats_t.size(0):
                    _scores_all = torch.ones(feats_t.size(0), device=dev)
                _conf_all = torch.tensor(
                    getattr(pl, 'unknown_conf_buffer', []), dtype=torch.float32, device=dev)
                if _conf_all.numel() != feats_t.size(0):
                    _conf_all = torch.zeros(feats_t.size(0), device=dev)
                if bool(getattr(self.cfg, 'UNKNOWN_DEBUG_STATS', True)) and hasattr(pl, 'compute_similarity'):
                    _kn_dbg = pl.compute_similarity(feats_t, 'known')
                    _bg_dbg = pl.compute_similarity(feats_t, 'background')
                    _k1 = _kn_dbg.max(dim=1).values if _kn_dbg.size(1) else torch.zeros(feats_t.size(0), device=dev)
                    _b1 = _bg_dbg.max(dim=1).values if _bg_dbg.size(1) else torch.zeros(feats_t.size(0), device=dev)
                    print(f"[UCandStats] n={feats_t.size(0)} "
                          f"score(mean/min/max)={_scores_all.mean():.3f}/{_scores_all.min():.3f}/{_scores_all.max():.3f} "
                          f"k1={_k1.mean():.3f} k1>=0.90={( _k1 >= 0.90).float().mean():.3f} "
                          f"b1={_b1.mean():.3f} b1>=0.90={(_b1 >= 0.90).float().mean():.3f}", flush=True)
                    _acc = getattr(self, '_u_route_acc', None)
                    if _acc is not None:
                        print(f"[RouteDiag] in={_acc['in']} routed(known/unk/bg)="
                              f"{_acc['known']}/{_acc['unk']}/{_acc['bg']} "
                              f"drops(min/gt/bg/conf/dup)="
                              f"{_acc['drop_min']}/{_acc['drop_gt']}/{_acc['drop_bg']}/"
                              f"{_acc['drop_conf']}/{_acc['drop_dup']}", flush=True)
                        for _k in _acc:
                            _acc[_k] = 0
                if bool(getattr(self.cfg, 'UNKNOWN_PRE_FILTER', True)) and feats_t.size(0) > 0:
                    _bg = pl.compute_similarity(feats_t, 'background')
                    _kn = pl.compute_similarity(feats_t, 'known')
                    _un = pl.compute_similarity(feats_t, 'unknown')
                    _n0 = feats_t.size(0)
                    _b_best = _bg.max(dim=1).values if _bg.size(1) else torch.zeros(_n0, device=dev)
                    _k_best = _kn.max(dim=1).values if _kn.size(1) else torch.zeros(_n0, device=dev)
                    _u_best = _un.max(dim=1).values if _un.size(1) else torch.zeros(_n0, device=dev)
                    _keep = torch.ones(_n0, dtype=torch.bool, device=dev)
                    if _bg.size(1):
                        _keep &= _b_best < float(getattr(self.cfg, 'SACD_PRE_BG_SIM', 0.85))
                    if _kn.size(1):
                        _keep &= _k_best < float(getattr(self.cfg, 'SACD_PRE_KNOWN_SIM', 0.9))
                    if _un.size(1):
                        _keep &= (_u_best - _b_best) >= float(getattr(self.cfg, 'SACD_PRE_BG_MARGIN', 0.1))
                    stats['u_pre_n'] = int(_n0)
                    stats['u_pre_keep'] = int(_keep.sum().item())
                    stats['u_pre_k'] = float(_k_best.mean().item()) if _k_best.numel() else 0.0
                    stats['u_pre_b'] = float(_b_best.mean().item()) if _b_best.numel() else 0.0
                    pl.last_pre_filter_stats = {
                        'n': int(_n0), 'keep': int(_keep.sum().item()),
                        'k': stats['u_pre_k'], 'b': stats['u_pre_b']}
                    feats_t = feats_t[_keep]
                    _scores_kept = _scores_all[_keep].tolist()
                    _conf_kept = _conf_all[_keep].tolist()
                    if self._save_unk:
                        _keep_list = _keep.cpu().tolist()
                        _bbox_kept = [b for b, k in zip(pl.unknown_bbox_buffer, _keep_list) if k]
                        _img_kept = [v for v, k in zip(pl.unknown_img_buffer, _keep_list) if k]
                        _giou_kept = [g for g, k in zip(pl.unknown_giou_buffer, _keep_list) if k]
                        _gtl_kept = [g for g, k in zip(pl.unknown_gtl_buffer, _keep_list) if k]
                else:
                    _scores_kept = _scores_all.tolist()
                    _conf_kept = _conf_all.tolist()
                    if self._save_unk:
                        _bbox_kept = list(pl.unknown_bbox_buffer)
                        _img_kept = list(pl.unknown_img_buffer)
                        _giou_kept = list(pl.unknown_giou_buffer)
                        _gtl_kept = list(pl.unknown_gtl_buffer)
                    stats['u_pre_n'] = int(feats_t.size(0))
                    stats['u_pre_keep'] = int(feats_t.size(0))
                    stats['u_pre_k'] = 0.0
                    stats['u_pre_b'] = 0.0
                    pl.last_pre_filter_stats = {
                        'n': int(feats_t.size(0)), 'keep': int(feats_t.size(0)), 'k': 0.0, 'b': 0.0}
                _min_samples = int(getattr(self.cfg, 'UNKNOWN_MIN_SAMPLES', 5))
                if feats_t.size(0) >= _min_samples:
                    pl.update_unknown_em(
                        feats_t,
                        max_unknown_protos=int(getattr(self.cfg, 'UNKNOWN_K_MAX', 20)),
                        new_proto_threshold=float(getattr(self.cfg, 'UNKNOWN_NEW_PROTO_THRESHOLD', 0.6)),
                        meta_scores=_scores_kept, meta_conf=_conf_kept)
                    if self._save_unk and len(feats_t) > 0:
                        _proto_ids = [l for l, _p in pl.unknown_protos.items() if _p.is_initialized()]
                        if _proto_ids:
                            _centers = F.normalize(torch.stack(
                                [pl.unknown_protos[l].mean for l in _proto_ids]), p=2, dim=1).to(dev)
                            _fn = F.normalize(feats_t, p=2, dim=1)
                            _sim = _fn @ _centers.T
                            _best, _bidx = _sim.max(dim=1)
                            _labels = [_proto_ids[j] for j in _bidx.tolist()]
                        else:
                            _labels = [-1] * feats_t.size(0)
                            _best = torch.zeros(feats_t.size(0), device=dev)
                        _recs_start = len(self._save_unknown_records)
                        for j in range(feats_t.size(0)):
                            self._save_unknown_records.append(dict(
                                step=int(gstep),
                                feat=feats_t[j].detach().cpu().numpy().astype(np.float32),
                                bbox=_bbox_kept[j],
                                image_key=_img_kept[j],
                                gt_iou=_giou_kept[j],
                                score=_scores_kept[j],
                                conf=_conf_kept[j],
                                true_class=_gtl_kept[j],
                                cluster=_labels[j],
                            ))
                        _save_dir = getattr(self, 'unknown_save_dir', '')
                        if _save_dir:
                            _new = self._save_unknown_records[_recs_start:]
                            if _new:
                                _fd = os.path.join(_save_dir, 'unknown_cands_flush')
                                try:
                                    os.makedirs(_fd, exist_ok=True)
                                    self._write_records_npz(
                                        _new, os.path.join(_fd, f"flush_{int(gstep):09d}.npz"))
                                except Exception as _e:
                                    print(f"[UNKNOWN-SAVE-WARN] flush dump {_e}", flush=True)
                    pl.unknown_buffer.clear()
                    pl.unknown_score_buffer.clear()
                    pl.unknown_conf_buffer.clear()
                    if self._save_unk:
                        pl.unknown_bbox_buffer = []
                        pl.unknown_img_buffer = []
                        pl.unknown_giou_buffer = []
                        pl.unknown_gtl_buffer = []
                else:
                    stats['u_retain_low'] = stats.get('u_retain_low', 0) + 1

            if (bool(getattr(self.cfg, 'BG_PROTO_ENABLE', True))
                    and self.bg_buffer
                    and gstep % flush_interval == 0):
                feats_t = torch.stack(self.bg_buffer).to(dev)
                pl.update_background_em(feats_t)
                self.bg_buffer = []

            if bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE', True)) and gstep % flush_interval == 0:
                stats['dedup'] = pl.dedup_unknown_vs_known(
                    threshold=float(getattr(self.cfg, 'UK_DEDUP_SIM', 0.9)))
                stats['dedup_bg'] = pl.dedup_unknown_vs_background(
                    threshold=float(getattr(self.cfg, 'BG_DEDUP_SIM', 0.85)))
                stats['dedup_uu'] = pl.dedup_unknown_vs_unknown(
                    threshold=float(getattr(self.cfg, 'UNKNOWN_MERGE_SIM', 0.9)))
        elif gstep % self.cfg.FLUSH_KNOWN_INTERVAL == 0:
            print(f"[FlushDbg] kmeans-branch gstep={gstep} ubuf={len(pl.unknown_buffer)}", flush=True)
            pl.flush_known_buffers()
            if bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE', True)) and pl.unknown_buffer:
                feats_t = torch.stack(pl.unknown_buffer)
                stats['unknown_clusters'] = pl.add_unknown_by_kmeans(
                    feats_t, k_max=int(getattr(self.cfg, 'UNKNOWN_K_MAX', 6)))
                pl.unknown_buffer.clear()
            if bool(getattr(self.cfg, 'BG_PROTO_ENABLE', True)) and self.bg_buffer:
                pl.background_buffer += self.bg_buffer
                self.bg_buffer = []
                pl.add_background_by_kmeans(
                    n_clusters=int(getattr(self.cfg, 'BG_NUM_PROTO', 4)),
                    min_sim=float(getattr(self.cfg, 'BG_CLUSTER_MIN_SIM', 0.3)),
                )
            if bool(getattr(self.cfg, 'UNKNOWN_PROTO_ENABLE', True)):
                stats['dedup'] = pl.dedup_unknown_vs_known(
                    threshold=float(getattr(self.cfg, 'UK_DEDUP_SIM', 0.9)))
                stats['dedup_bg'] = pl.dedup_unknown_vs_background(
                    threshold=float(getattr(self.cfg, 'BG_DEDUP_SIM', 0.85)))

        stats.update(self._collect_stats(features, known_idx, unknown_idx, bg_idx, dev,
                                         stats.get('n_bg_edge', 0)))
        stats['u_buf'] = len(getattr(pl, 'unknown_buffer', []))
        stats['u_cand'] = len(getattr(pl, 'unknown_candidate_buffer', []))
        stats['u_k'] = int(getattr(pl, 'last_sacd_k', 0))
        stats['u_sim'] = getattr(pl, 'last_unknown_sim_stats', (0.0, 0.0, 0.0))
        _pre = getattr(pl, 'last_pre_filter_stats', {})
        stats['u_pre_n'] = int(_pre.get('n', 0))
        stats['u_pre_keep'] = int(_pre.get('keep', 0))
        stats['u_pre_k'] = float(_pre.get('k', 0.0))
        stats['u_pre_b'] = float(_pre.get('b', 0.0))

        loss_dict = {
            'total_loss': total,
            'supcon_loss': supcon_loss,
            'obj_loss': obj_loss,
            'cls_loss': cls_loss,
            'aux_cls_loss': aux_cls_loss,
            'consistency_loss': consistency_loss,
            'qp_loss': qp_loss,
            'pull_toward_loss': pull_toward_loss,
            'mmd_preserve_loss': mmd_preserve_loss,
            'inv_push_loss': inv_push_loss,
            'uk_sep_loss': uk_sep_loss,
            'uproto_loss': uproto_loss,
            'conflict_push_loss': conflict_push_loss,
            'proto_feat_align_loss': proto_feat_align_loss,
            'kbg_loss': kbg_loss,
            'ortho_loss': ortho_loss,
            'att_ent_loss': att_ent_loss,
            'pc_unknown_loss': pc_u,
            'pc_bg_loss': pc_b,
            'push_loss': push_loss,
            'mmd_known_loss': mmd_k,
            'mmd_unknown_loss': mmd_u,
            'mmd_bg_loss': mmd_b,
        }
        return loss_dict, stats

    @torch.no_grad()
    def refresh_known_prototypes_task_end(self, loader, max_class_samples=200):
        """任务末用"当前特征"的干净 GT 样本逐类重算原型。

        论文式存储: 原型 = 距该类均值最近的具体样本特征(非均值)。
        在训练结束后的稳定特征上重新执行前向，并更新解耦模式下的 GMM 参数。
        """
        per = {}
        is_decoupled = hasattr(self.prototype_lib, 'known_protos')
        if is_decoupled:
            known_ids = set(self.prototype_lib.known_protos.keys())
        else:
            known_ids = {it[0] for it in self.prototype_lib.known_library}

        for images, targets, _paths in loader:
            img = (images[0].clamp(0, 1) * 255).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
            t = targets[0]
            if not t.numel():
                continue
            instances, inst_known, inst_labels, _ = self.extract_instances(
                np.ascontiguousarray(img), key=_paths[0],
                gt_boxes=t[:, :4], gt_labels=t[:, 4])
            crops = [i[0] for i in instances]
            if not crops:
                continue
            crop_batch = torch.stack([self._resize_and_normalize(c).to(self.device) for c in crops])
            _mw = None
            if bool(getattr(self.cfg, 'MASK_WEIGHTED_ATTN', True)):
                _mw = self._compute_patch_mask_weights(
                    [i[2] for i in instances], [list(i[1]) for i in instances],
                    self.extractor.backbone.patch_size)
            feats = torch.cat([
                self.extractor(crop_batch[j:j + 64],
                               mask_weights=(_mw[j:j + 64] if _mw is not None else None))
                for j in range(0, crop_batch.size(0), 64)], 0)
            for f, kn, lb in zip(feats, inst_known, inst_labels):
                if kn and lb is not None and int(lb) in known_ids:
                    per.setdefault(int(lb), []).append(f.detach().cpu())
                    if len(per[int(lb)]) >= max_class_samples:
                        per[int(lb)] = per[int(lb)][:max_class_samples]

        n_ok = 0
        for lb, fl in per.items():
            feats = torch.stack(fl).to(self.device)
            mean = F.normalize(feats.mean(dim=0), p=2, dim=0).detach()
            sims = F.cosine_similarity(feats, mean.unsqueeze(0))
            center = F.normalize(feats[int(sims.argmax().item())], p=2, dim=0).detach().cpu()
            mean_sim = float(sims.mean().item())
            std_sim = float(sims.std().item()) if len(sims) > 1 else 0.1

            feats_centered = feats - mean.unsqueeze(0)
            cov = (feats_centered ** 2).mean(dim=0).clamp(min=1e-4).detach().cpu()

            if hasattr(self.prototype_lib, '_select_support_samples'):
                support_idx = self.prototype_lib._select_support_samples(feats, center.to(feats.device))
            else:
                center_sims = F.cosine_similarity(feats, center.unsqueeze(0).to(feats.device))
                support_idx = center_sims.topk(min(5, len(feats))).indices.tolist()
            support = [feats[j].detach().cpu().clone() for j in support_idx]

            if is_decoupled:
                proto = self.prototype_lib.known_protos.get(lb)
                if proto is not None:
                    proto.mean = center.clone()
                    proto.cov = cov.clone()
                    proto.mean_sim = mean_sim
                    proto.support_samples = support
                    proto.count = len(fl)
                    n_ok += 1
            else:
                for i, (l, *_r) in enumerate(self.prototype_lib.known_library):
                    if l == lb:
                        self.prototype_lib.known_library[i] = (lb, center, mean_sim, std_sim, support)
                        break
                self.prototype_lib.known_centers[lb] = [center]
                self.prototype_lib.support_samples[lb] = support
                n_ok += 1

        logger.info(f"[TaskEnd] 干净重算已知原型: {n_ok}/{len(known_ids)} 类 "
                    f"(存储=最近样本特征, 模式={'解耦GMM' if is_decoupled else '传统'})")

    @torch.no_grad()
    def reconcile_unknown_at_task_start(self, loader, max_class_samples=30):
        """任务开始对账: 用新任务 GT 已知类的干净特征, 删掉与之 cos 过高的旧未知原型。

        背景: task1 的未知类(如柜子)到 task2 成为已知类, 若 task1 累积的旧未知原型残留,
        训练时已知/未知两条通道会竞争同一物体特征。任务开始(编码器尚未漂移)旧未知原型
        与新已知特征同处一个特征空间, cos 可直接比较 → 高相似即同一物体, 删未知保留已知
        (与 task-end 重算前已知原型不同, 这里不需要触碰已知库, 只清理未知库)。

        返回被删除的未知原型标签列表(由调用方决定如何跨卡同步/落地)。
        """
        pl = self.prototype_lib
        u_labels, u_centers = pl.get_unknown_prototypes()
        if not u_labels or u_centers is None or u_centers.numel() == 0:
            return []
        sim_th = float(getattr(self.cfg, 'TASK_START_UK_RECONCILE_SIM', 0.8))
        u_c = F.normalize(u_centers, dim=1).to(self.device)
        hit: dict = {}
        n_class_feat = 0
        for images, targets, _paths in loader:
            img = (images[0].clamp(0, 1) * 255).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
            t = targets[0]
            if not t.numel():
                continue
            instances, inst_known, inst_labels, _ = self.extract_instances(
                np.ascontiguousarray(img), key=_paths[0],
                gt_boxes=t[:, :4], gt_labels=t[:, 4])
            crops = [i[0] for i in instances]
            if not crops:
                continue
            crop_batch = torch.stack([self._resize_and_normalize(c).to(self.device) for c in crops])
            _mw = None
            if bool(getattr(self.cfg, 'MASK_WEIGHTED_ATTN', True)):
                _mw = self._compute_patch_mask_weights(
                    [i[2] for i in instances], [list(i[1]) for i in instances],
                    self.extractor.backbone.patch_size)
            feats = torch.cat([
                self.extractor(crop_batch[j:j + 64],
                               mask_weights=(_mw[j:j + 64] if _mw is not None else None))
                for j in range(0, crop_batch.size(0), 64)], 0)
            for f, kn, lb in zip(feats, inst_known, inst_labels):
                if not (kn and lb is not None):
                    continue
                n_class_feat += 1
                sims = F.cosine_similarity(f.unsqueeze(0), u_c)
                s, j = float(sims.max().item()), int(sims.argmax().item())
                if s > sim_th:
                    ul = u_labels[j]
                    if s > hit.get(ul, -1.0):
                        hit[ul] = s
        removed = list(hit.keys())
        for ul in removed:
            self._remove_unknown_proto(ul)
        logger.info(f"[TaskStart] 未知原型对账: 新任务已知样本={n_class_feat} "
                    f"删除与新已知类相似(cos>{sim_th})的旧未知原型 {len(removed)} 个 "
                    f"-> {removed} (剩余 {len(pl.unknown_library)})")
        return removed

    def _remove_unknown_proto(self, lbl):
        """从原型库删除一个未知原型(解耦 GMM dict / 传统 list 两种存储)。"""
        pl = self.prototype_lib
        if self.use_decoupled_proto:
            pl.unknown_protos.pop(lbl, None)
        else:
            pl.unknown_library = [it for it in pl.unknown_library if it[0] != lbl]
            pl.support_samples.pop(lbl, None)

    def _collect_stats(self, features, known_idx, unknown_idx, bg_idx, dev,
                       n_bg_edge: int = 0):
        s = {}
        s['cnt_known'] = len(known_idx)
        s['cnt_unknown'] = len(unknown_idx)
        s['cnt_bg'] = len(bg_idx)
        s['n_bg_edge'] = int(n_bg_edge)
        known_sim = self.prototype_lib.compute_similarity(features, 'known')
        unknown_sim = self.prototype_lib.compute_similarity(features, 'unknown')
        s['gt_max_known_mean'] = 0.0
        if known_idx and known_sim.size(1):
            s['gt_max_known_mean'] = float(
                known_sim[known_idx].max(dim=1)[0].mean().item())
        s['n_known_proto'] = sum(
            len(self.prototype_lib.known_centers.get(it[0], [it[1]]))
            for it in self.prototype_lib.known_library)
        s['n_unknown_proto'] = len(self.prototype_lib.unknown_library)
        s['bg_proto'] = self.bg_proto is not None
        s['bg_n_dropped'] = int(self.bg_n_dropped)
        s['bg_buf'] = len(self.bg_buffer)
        s['bg_lib'] = len(self.prototype_lib.background_library)
        _as = getattr(self, 'stats_assigned', None) or {}
        s['a_known'] = _as.get('known', 0)
        s['a_unknown'] = _as.get('unknown', 0)
        s['a_bg'] = _as.get('background', 0)
        s['a_noise'] = _as.get('noise', 0)
        _pc = getattr(self, 'prop_reason_counts', None) or {}
        for _r in ('noise', 'dup', 'known_dup', 'part', 'background', 'object'):
            s[f'prop_{_r}'] = _pc.get(_r, 0)
        labels_k, protos = self.prototype_lib.get_known_prototypes()
        if protos is not None and len(protos) >= 2:
            gram = F.normalize(protos, dim=1) @ F.normalize(protos, dim=1).t()
            pairs = []
            for i in range(gram.shape[0]):
                for j in range(i + 1, gram.shape[0]):
                    pairs.append((int(labels_k[i]), int(labels_k[j]),
                                  float(gram[i, j].abs().item())))
            sims = [p[2] for p in pairs]
            s['known_pairwise_sim'] = float(np.mean(sims))
            s['known_pairwise_max'] = float(max(sims))
            s['known_pairwise_min'] = float(min(sims))
            s['known_conflict_pairs'] = int(sum(1 for v in sims if v > 0.8))
            s['known_top_conflicts'] = sorted(pairs, key=lambda x: -x[2])[:3]
        else:
            s['known_pairwise_sim'] = s['known_pairwise_max'] = s['known_pairwise_min'] = 0.0
            s['known_conflict_pairs'] = 0
            s['known_top_conflicts'] = []
        intra = [it[3] for it in self.prototype_lib.known_library]
        s['known_mean_intra_sim'] = float(np.mean(intra)) if intra else 0.0
        _, uprotos = self.prototype_lib.get_unknown_prototypes()
        if uprotos is not None and len(uprotos) >= 2:
            ug = F.normalize(uprotos, dim=1) @ F.normalize(uprotos, dim=1).t()
            umask = ~torch.eye(ug.shape[0], dtype=torch.bool, device=ug.device)
            _uv = ug[umask].abs()
            s['unknown_pairwise_sim'] = float(_uv.mean().item())
            s['unknown_pairwise_max'] = float(_uv.max().item())
            s['unknown_conflict_pairs'] = int((_uv > 0.9).sum().item())
        else:
            s['unknown_pairwise_sim'] = 0.0
            s['unknown_pairwise_max'] = 0.0
            s['unknown_conflict_pairs'] = 0
        if known_sim.size(1) and known_sim.numel():
            s['max_known_sim'] = float(known_sim.max().item())
        else:
            s['max_known_sim'] = 0.0
        if unknown_sim.size(1) and unknown_sim.numel():
            s['max_unknown_sim'] = float(unknown_sim.max().item())
        else:
            s['max_unknown_sim'] = 0.0
        if features.nelement():
            s['feat_norm'] = float(features.norm(dim=1).mean().item())
        _ae = getattr(self.extractor, '_last_attn_entropy', None)
        s['attn_entropy'] = _ae if _ae is not None else 1.0
        return s

    def _empty_loss_dict(self):
        zero = torch.tensor(0.0, device=self.device)
        return {k: zero for k in
                ['total_loss', 'supcon_loss', 'pc_unknown_loss', 'pc_bg_loss',
                 'push_loss', 'mmd_known_loss', 'mmd_unknown_loss', 'mmd_bg_loss',
                 'conflict_push_loss']}

    def _ensure_eus(self):
        """Lazily load the fine-tuned projector and the EUS routing head.

        EUS_PROJ_PATH is applied *after* checkpoint load on purpose: the handoff
        checkpoint carries the original projector, and the EUS variant must not
        be overwritten by load_checkpoint.
        """
        if getattr(self, '_eus_head', None) is not None:
            return self._eus_head
        _proj_path = str(getattr(self.cfg, 'EUS_PROJ_PATH', ''))
        if _proj_path and os.path.exists(_proj_path):
            _sd = torch.load(_proj_path, map_location='cpu')['state']
            self.extractor.projector.load_state_dict(_sd)
            print(f'[EUS] projector <- {_proj_path}', flush=True)
        _head_path = str(getattr(self.cfg, 'EUS_HEAD_PATH', ''))
        if not (_head_path and os.path.exists(_head_path)):
            return None
        from train_eus_head import build_head
        _hd = torch.load(_head_path, map_location='cpu')
        _head = build_head(_hd['dim'], _hd.get('k', 128), bool(_hd.get('mlp', False))).to(self.device)
        _head.load_state_dict(_hd['state'])
        _head.eval()
        self._eus_head = _head
        print(f"[EUS] head <- {_head_path} tau={getattr(self.cfg,'EUS_TAU',-0.4)} "
              f"obj_max={getattr(self.cfg,'EUS_OBJ_MAX',0.9)}", flush=True)
        return _head

    @torch.no_grad()
    def inference(self, image_np, key=None, gt_boxes=None, gt_labels=None,
                  auto_enable=True, return_cands=False, return_bg=False):
        """返回 list[{'bbox','seg','label','score','kind'}]。

        gt_boxes/gt_labels/auto_enable 只用于诊断（GT 框提示上界），
        默认 None/True 保持正式推理的纯自动掩码路径。

        kind='known'  -> label 为已知 int 码; kind='unknown' -> label 为未知簇名 'u0'/'u1'..
        kind='background'/'noise' 不输出(三库竞争归属)。
        return_bg=True 时把 thingness/logic 压回 bg 的候选也 append 成 kind='bg'
        (默认 False 丢弃), 供可视化核对三类别路由。

        分类发生在"SAM2 裁剪下来的实例小图"上(模型输入=裁剪 crop)；
        输出 bbox 直接取 SAM2 在整图坐标系下的掩码 bbox(inst[1])，
        即"分类在裁剪图上、检测框落回原图"的坐标映射在提取阶段已完成，无需二次投影。

        return_cands=True: 额外返回 (results, cand_boxes)。cand_boxes 为
        extract_instances 输出的全部候选 bbox（已过 SAM2 检测+提取门槛、
        但未做三库 known/unknown/background 路由），用于诊断"候选覆盖"。
        """
        instances, _, _, _ = self.extract_instances(
            image_np, key=key, gt_boxes=gt_boxes, gt_labels=gt_labels,
            auto_enable=auto_enable)
        results = []
        cand_boxes = [list(x[1]) for x in instances] if return_cands else None
        if not instances:
            return (results, cand_boxes) if return_cands else results
        _eus_delta = None
        if bool(getattr(self.cfg, 'ROUTER_EUS_ENABLE', False)):
            try:
                _eus_head = self._ensure_eus()
                if _eus_head is not None:
                    _eus_delta = None
            except Exception as _e:
                print(f"[EUS] init failed: {_e}", flush=True)
        crop_batch = torch.stack([self._resize_and_normalize(c[0]).to(self.device) for c in instances])
        _mw = None
        if bool(getattr(self.cfg, 'MASK_WEIGHTED_ATTN', True)):
            _mw = self._compute_patch_mask_weights(
                [c[2] for c in instances], [list(c[1]) for c in instances],
                self.extractor.backbone.patch_size)
        _bs = max(1, int(getattr(self.cfg, 'INFER_CROP_BATCH', 16)))
        _feats, _pooled, _proj_outs = [], [], []
        for i in range(0, crop_batch.size(0), _bs):
            _feats.append(self.extractor(
                crop_batch[i:i + _bs],
                mask_weights=(_mw[i:i + _bs] if _mw is not None else None)))
            _pooled.append(self.extractor._last_pooled.detach())
            _proj_outs.append(self.extractor._last_proj_out.detach())
        features = torch.cat(_feats, dim=0) if len(_feats) > 1 else _feats[0]
        pooled = torch.cat(_pooled, dim=0) if len(_pooled) > 1 else _pooled[0]
        proj_out = torch.cat(_proj_outs, dim=0) if len(_proj_outs) > 1 else _proj_outs[0]
        if getattr(self.cfg, 'OBJ_HEAD_ENABLE', False) and hasattr(self, 'obj_head'):
            _obj = torch.sigmoid(self.obj_head(pooled)).detach()
        else:
            _obj = torch.zeros(len(instances), device=self.device)
        _det = torch.tensor([float(x[3]) for x in instances],
                            dtype=torch.float32, device=self.device)
        if bool(getattr(self.cfg, 'ROUTER_EUS_ENABLE', False)) and getattr(self, '_eus_head', None) is not None:
            with torch.no_grad():
                _, _, _eus_delta = self._eus_head(features)

        k_labels, k_protos = self.prototype_lib.get_known_prototypes()
        u_labels, _ = self.prototype_lib.get_unknown_prototypes()
        _known_conf = None
        _aux_prob = None
        if ((bool(getattr(self.cfg, 'ROUTER_USE_AUX_CONF', True))
                or bool(getattr(self.cfg, 'ROUTER_AUX_CLASS', False)))
                and hasattr(self.extractor, 'aux_classifier')):
            try:
                _aux_logits = self.extractor.aux_classifier(proj_out)
                _aux_prob = _aux_logits.softmax(dim=1)
                _known_conf = _aux_prob.max(dim=1).values
            except Exception as _e:
                print(f"[Router] aux conf unavailable: {_e}", flush=True)
        use_mahal = bool(getattr(self.prototype_lib, 'use_mahalanobis', False))
        k_sim = self.prototype_lib.compute_similarity(features, 'known', use_mahalanobis=use_mahal)
        u_sim = self.prototype_lib.compute_similarity(features, 'unknown', use_mahalanobis=use_mahal)
        b_sim = self.prototype_lib.compute_similarity(features, 'background', use_mahalanobis=use_mahal)
        zeros = torch.zeros(len(instances), 1, device=self.device)
        _tn = None
        _tn_tau = float(getattr(self.cfg, 'THINGNESS_TAU', 0.0))
        if (self.thingness_enable and self.thingness_prior is not None
                and bool(getattr(self.cfg, 'THINGNESS_INFER', False)) and len(instances)):
            try:
                if self.thingness_mlp:
                    _tnf = self._thingness_dual_feats(
                        image_np, [c[2] for c in instances], [c[1] for c in instances])
                else:
                    _tnf = self._thingness_pool_feats(image_np, [c[2] for c in instances])
                _tn = self.thingness_prior(
                    torch.as_tensor(np.stack(_tnf), dtype=torch.float32, device=self.device)
                ).detach().cpu().tolist()
            except Exception as _e:
                print(f"[Thingness] inference prior fail: {_e}", flush=True)
                _tn = None
        _bg_sup_n = 0
        if (b_sim.size(1) and _tn is not None
                and bool(getattr(self.cfg, 'BG_SUPPRESS_ENABLE', False))):
            _H, _W = image_np.shape[:2]
            _amax = float(getattr(self.cfg, 'BG_SUPPRESS_AREA_MAX', 0.80))
            _aspmax = float(getattr(self.cfg, 'BG_SUPPRESS_ASPECT_MAX', 20.0))
            _fillmin = float(getattr(self.cfg, 'BG_SUPPRESS_FILL_MIN', 0.06))
            for j, inst in enumerate(instances):
                if float(_tn[j]) < _tn_tau:
                    continue
                try:
                    bb = inst[1]
                    bw = float(bb[2] - bb[0]); bh = float(bb[3] - bb[1])
                    if bw <= 0 or bh <= 0:
                        continue
                    area_r = (bw * bh) / float(_H * _W)
                    aspect = max(bw, bh) / min(bw, bh)
                    if area_r >= _amax or aspect >= _aspmax:
                        continue
                    seg = inst[2]
                    if seg is not None:
                        _s = np.asarray(seg, dtype=bool)
                        if _s.sum() / (bw * bh) < _fillmin:
                            continue
                    b_sim[j, :] = -100.0
                    _bg_sup_n += 1
                except Exception:
                    continue
        if _bg_sup_n:
            print(f"[BG-suppress] suppressed {_bg_sup_n}/{len(instances)} tn>=TAU real-object candidates", flush=True)
        cats, labs, scs = assign_three(
            k_sim if k_sim.size(1) else zeros,
            u_sim if u_sim.size(1) else zeros,
            b_sim if b_sim.size(1) else zeros,
            k_labels, u_labels, self.cfg,
            known_conf=_known_conf, obj_score=_det,
        )
        _n = len(instances)
        _kbest = k_sim.max(dim=1)[0] if k_sim.size(1) else torch.full((_n,), -1.0, device=self.device)
        _ubest = u_sim.max(dim=1)[0] if u_sim.size(1) else torch.full((_n,), -1.0, device=self.device)
        _bbest = b_sim.max(dim=1)[0] if b_sim.size(1) else torch.full((_n,), -1.0, device=self.device)
        if k_sim.size(1) > 1:
            _ksecond = k_sim.topk(2, dim=1)[0][:, 1]
        else:
            _ksecond = _kbest
        if u_sim.size(1) > 1:
            _usecond = u_sim.topk(2, dim=1)[0][:, 1]
        else:
            _usecond = _ubest
        _tn_demote_n = 0
        _tn_demote_known = 0
        _tn_demote_unknown = 0
        for j, inst in enumerate(instances):
            cat = cats[j]
            _orig_cat = cat
            _orig_label = int(labs[j]) if labs[j] is not None else -1
            _orig_score = float(scs[j])
            if _tn is not None and cat in ('known', 'unknown') and float(_tn[j]) < _tn_tau:
                cat = 'bg'
                _tn_demote_n += 1
                if _orig_cat == 'known':
                    _tn_demote_known += 1
                else:
                    _tn_demote_unknown += 1
            _al, _ac = -1, 0.0
            if _aux_prob is not None:
                _al = int(_aux_prob[j].argmax().item())
                _ac = float(_aux_prob[j].max().item())
            if _aux_prob is not None and bool(getattr(self.cfg, 'ROUTER_AUX_CLASS', False)):
                _thr = float(getattr(self.cfg, 'AUX_KNOWN_CONF', 0.5))
                if cat == 'known' and _al < 20:
                    labs[j] = _al
                    scs[j] = _ac
                    if (_ac < _thr and bool(getattr(self.cfg, 'AUX_DEMOTE_KNOWN', False))
                            and u_labels):
                        cat = 'unknown'
                        labs[j] = u_labels[int(u_sim[j].argmax().item())]
                        scs[j] = max(float(_ubest[j]), float(_det[j]))
                elif (cat == 'known' and _al >= 20
                      and bool(getattr(self.cfg, 'AUX_DEMOTE_KNOWN', False)) and u_labels):
                    cat = 'unknown'
                    labs[j] = u_labels[int(u_sim[j].argmax().item())]
                    scs[j] = max(float(_ubest[j]), float(_det[j]))
                elif cat in ('unknown', 'amb') and _al < 20 and _ac >= _thr:
                    cat = 'known'
                    labs[j] = _al
                    scs[j] = _ac
            if bool(getattr(self.cfg, 'ROUTER_OPEN_NOVELTY_ENABLE', False)):
                _ka = float(getattr(self.cfg, 'ROUTER_KNOWN_AUX_CONF', 0.50))
                _ks = float(getattr(self.cfg, 'ROUTER_KNOWN_SIM', 0.65))
                _kd = float(getattr(self.cfg, 'ROUTER_KNOWN_DET', 0.50))
                _oa = float(getattr(self.cfg, 'ROUTER_OPEN_AUX_MAX', 0.20))
                _os = float(getattr(self.cfg, 'ROUTER_OPEN_SIM_MAX', 0.65))
                _od = float(getattr(self.cfg, 'ROUTER_OPEN_DET_MIN', 0.60))
                _detj = float(_det[j])
                _kj = float(_kbest[j])
                _upr = float(getattr(self.cfg, 'ROUTER_UPGRADE_SIM', 0.75))
                _can_unknown = (_detj >= _od and _ac < _oa and _kj < _os)
                _u0 = (u_labels[0] if u_labels else 'u0')
                if cat == 'known' and not (_ac >= _ka and _kj >= _ks and _detj >= _kd):
                    if _kj >= _upr and _detj >= _kd:
                        cat = 'known'
                        labs[j] = (int(k_labels[int(k_sim[j].argmax().item())])
                                   if k_labels else int(labs[j]))
                        scs[j] = max(_kj, _detj)
                    elif _can_unknown:
                        cat = 'unknown'
                        labs[j] = _u0
                        scs[j] = _detj * max(0.0, 1.0 - _ac)
                    else:
                        continue
                elif (cat in ('unknown', 'amb')
                        and _kj >= _upr
                        and _detj >= _kd):
                    cat = 'known'
                    labs[j] = (int(k_labels[int(k_sim[j].argmax().item())])
                               if k_labels else int(labs[j]))
                    scs[j] = max(_kj, _detj)
                elif cat in ('unknown', 'amb') and _can_unknown:
                    cat = 'unknown'
                    labs[j] = _u0
                    scs[j] = _detj * max(0.0, 1.0 - _ac)
            if _eus_delta is not None and cat == 'known':
                _ns = int(getattr(self.cfg, 'EUS_OLD_CLASS_IMMUNE_BELOW', -1))
                _nsc = (int(k_labels[int(k_sim[j].argmax().item())])
                        if k_labels else int(labs[j]))
                _nss = float(getattr(self.cfg, 'EUS_NEW_CLASS_SIM_MIN', 0.75))
                _immune = (_ns >= 0 and _nsc < _ns
                           and float(_kbest[j]) >= _nss)
                if (not _immune
                        and float(_eus_delta[j]) > float(getattr(self.cfg, 'EUS_TAU', -0.4))
                        and float(_obj[j]) < float(getattr(self.cfg, 'EUS_OBJ_MAX', 0.9))):
                    cat = 'unknown'
                    labs[j] = (u_labels[0] if u_labels else 'u0')
            _om = float(getattr(self.cfg, 'ROUTER_OLD_MARGIN_MIN', -1.0))
            if _om >= 0.0 and cat == 'known':
                _kcls = (int(k_labels[int(k_sim[j].argmax().item())])
                         if k_labels else int(labs[j]))
                _m0 = float(_kbest[j]) - max(float(_ubest[j]), float(_bbest[j]))
                if (_kcls < int(getattr(self.cfg, 'ROUTER_OLD_CLASS_CEIL', 20))
                        and _m0 < _om):
                    if u_labels:
                        cat = 'unknown'
                        labs[j] = u_labels[0]
                        scs[j] = float(_det[j]) * max(0.0, 1.0 - _ac)
                    else:
                        continue
            if cat == 'known':
                if float(_obj[j]) < float(getattr(self.cfg, 'INFER_KNOWN_OBJ_THRESH', 0.0)):
                    continue
                _margin = float(_kbest[j]) - max(float(_ubest[j]), float(_bbest[j]))
                _intra = float(_kbest[j]) - float(_ksecond[j])
                results.append({
                    'bbox': inst[1], 'seg': inst[2],
                    'label': int(labs[j]), 'score': float(scs[j]), 'kind': 'known',
                    'margin': _margin, 'intra': _intra,
                    'obj': float(_obj[j]),
                    'thingness': float(_tn[j]) if _tn is not None else None,
                    'aux_label': _al, 'aux_conf': _ac,
                    'orig_kind': _orig_cat, 'orig_label': _orig_label,
                    'orig_score': _orig_score,
                    'feat': pooled[j].detach().cpu().numpy().astype(np.float32),
                })
            elif cat == 'unknown':
                if float(_obj[j]) < float(getattr(self.cfg, 'INFER_UNKNOWN_OBJ_THRESH', 0.0)):
                    continue
                _margin = float(_ubest[j]) - max(float(_kbest[j]), float(_bbest[j]))
                _intra = float(_ubest[j]) - float(_usecond[j])
                results.append({
                    'bbox': inst[1], 'seg': inst[2],
                    'label': labs[j], 'score': float(scs[j]), 'kind': 'unknown',
                    'margin': _margin, 'intra': _intra,
                    'obj': float(_obj[j]),
                    'thingness': float(_tn[j]) if _tn is not None else None,
                    'aux_label': _al, 'aux_conf': _ac,
                    'orig_kind': _orig_cat, 'orig_label': _orig_label,
                    'orig_score': _orig_score,
                    'feat': pooled[j].detach().cpu().numpy().astype(np.float32),
                })
            elif cat == 'bg' and return_bg:
                results.append({
                    'bbox': inst[1], 'seg': inst[2],
                    'label': None, 'score': float(_orig_score), 'kind': 'bg',
                    'thingness': float(_tn[j]) if _tn is not None else None,
                    'obj': float(_obj[j]),
                    'orig_kind': _orig_cat, 'orig_label': _orig_label,
                    'orig_score': _orig_score,
                })
        if _tn is not None:
            print(f"[Thingness] infer demote: {_tn_demote_n} (known={_tn_demote_known}, unknown={_tn_demote_unknown}), n_out={len(results)}", flush=True)
        if return_cands:
            return results, cand_boxes
        return results
    def load_objhead_pretrain(self, path):
        """用 COCO-80 离线预训练物体性头初始化 self.obj_head（先验初始化）。

        预训练权重与模型 ObjectnessHead(in_dim=1024, hidden, dropout) 完全同名,
        直接 load_state_dict。载入后 _obj_steps 归零, 使 warmup 从头计时。
        返回 True 表示成功。
        """
        if self.obj_head is None:
            logger.info("[ObjHead] OBJ_HEAD_PRETRAIN 已设定但 OBJ_HEAD_ENABLE=False，忽略")
            return False
        try:
            raw = torch.load(path, map_location=self.device)
            sd = raw.get('model', raw)
            self.obj_head.load_state_dict(sd)
            self._obj_steps = 0
            logger.info(f"[ObjHead] 先验初始化自 {path} (val-AUC={raw.get('val_auc', '?')})")
            return True
        except Exception as e:
            logger.warning(f"[ObjHead] 先验初始化失败, 保持随机, 继续: {e}")
            return False

    def save_checkpoint(self, path, epoch=None, task=None):
        payload = {
            'extractor': self.extractor.state_dict(),
            'global_step': self.global_step,
            'prototype_lib': self.prototype_lib.state_dict(),
            'bg_proto': self.bg_proto.detach().cpu() if self.bg_proto is not None else None,
            'bg_buffer': [t.detach().cpu() for t in self.bg_buffer[-1024:]],
            'epoch': epoch,
            'task': task,
        }
        if self.obj_head is not None:
            payload['obj_head'] = self.obj_head.state_dict()
            payload['obj_steps'] = int(self._obj_steps)
        torch.save(payload, path)

    def load_checkpoint(self, path, task_id=None, backbone_from_pretrained=None):
        """加载 checkpoint。

        backbone_from_pretrained: True 时丢弃 ckpt 里的 backbone.* 权重，只加载
        非骨干部分（池化/投影/原型库）。骨干权重应来自 DINOv2 预训练权重。
        默认 None = 跟随 config：DINOV2_UNFREEZE_LAST_N_BLOCKS==0 时自动启用。
        """
        ckpt = torch.load(path, map_location=self.device)
        sd = ckpt['extractor']
        if backbone_from_pretrained is None:
            try:
                from config.config import config as _cfg
                backbone_from_pretrained = int(
                    getattr(_cfg, "DINOV2_UNFREEZE_LAST_N_BLOCKS", 0)) == 0
            except Exception:
                backbone_from_pretrained = False
        if backbone_from_pretrained:
            n_drop = sum(1 for k in sd if k.startswith("backbone."))
            sd = {k: v for k, v in sd.items() if not k.startswith("backbone.")}
            if n_drop:
                logger.info(f"[ckpt] 跳过 ckpt 中 {n_drop} 个骨干张量，骨干使用 DINOv2 预训练权重")
        old_aux_w = sd.get('aux_classifier.2.weight')
        new_head = self.extractor.aux_classifier[2]
        aux_mismatch = (old_aux_w is not None
                        and tuple(old_aux_w.shape) != tuple(new_head.weight.shape))
        if aux_mismatch:
            sd_main = {k: v for k, v in sd.items()
                       if k not in ('aux_classifier.2.weight', 'aux_classifier.2.bias')}
            self.extractor.load_state_dict(sd_main, strict=False)
            old_n = int(old_aux_w.shape[0])
            new_n = int(new_head.weight.shape[0])
            if int(old_aux_w.shape[1]) == int(new_head.weight.shape[1]):
                keep = min(old_n, new_n)
                with torch.no_grad():
                    new_head.weight[:keep].copy_(old_aux_w[:keep].to(new_head.weight.device))
                    old_aux_b = sd.get('aux_classifier.2.bias')
                    if old_aux_b is not None and old_aux_b.numel() >= keep:
                        new_head.bias[:keep].copy_(old_aux_b[:keep].to(new_head.bias.device))
                    if new_n > old_n:
                        nn.init.normal_(new_head.weight[old_n:], mean=0.0, std=0.01)
                        new_head.bias[old_n:].zero_()
                logger.info(f"[ckpt] aux head 扩类 {old_n} -> {new_n}，前 {keep} 类权重已保留")
        else:
            self.extractor.load_state_dict(sd, strict=False)
        obj_sd = ckpt.get('obj_head')
        if self.obj_head is not None:
            if obj_sd is not None:
                obj_sd = {(k[7:] if k.startswith('module.') else k): v
                          for k, v in obj_sd.items()}
                try:
                    self.obj_head.load_state_dict(obj_sd)
                    self._obj_steps = int(ckpt.get('obj_steps', 0))
                    logger.info(f"[ckpt] 恢复 obj_head，obj_steps={self._obj_steps}")
                except Exception as e:
                    self._obj_steps = 0
                    logger.warning(f"[ckpt] obj_head 加载失败，保持随机初始化: {e}")
            else:
                _pp = getattr(self.cfg, 'OBJ_HEAD_PRETRAIN', '') or ''
                if _pp and self.load_objhead_pretrain(_pp):
                    logger.info("[ckpt] checkpoint 无 obj_head，用 COCO-80 先验初始化物体性头")
                else:
                    self._obj_steps = 0
                    logger.warning("[ckpt] checkpoint 无 obj_head，物体性头随机初始化，"
                                   "续训将重新 warmup")
        else:
            self._obj_steps = 0
            if obj_sd is not None:
                logger.info("[ckpt] 当前 OBJ_HEAD_ENABLE=False，忽略 ckpt 中的 obj_head")
        self.global_step = ckpt.get('global_step', 0)
        self.prototype_lib.load_state_dict(ckpt['prototype_lib'], device=self.device)
        bp = ckpt.get('bg_proto')
        self.bg_proto = bp.to(self.device) if bp is not None else None
        self.bg_buffer = [t.cpu() for t in (ckpt.get('bg_buffer') or [])]
        self.bg_n_dropped = 0
        self._last_task_id = task_id if task_id is not None else ckpt.get('task')
