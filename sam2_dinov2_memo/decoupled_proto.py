"""
Decoupled prototype update with a Gaussian mixture model (GMM-EM).

核心思想：
  原型被建模为高斯混合模型(GMM)的组件，通过在线EM风格的更新过程
  独立于编码器的损失函数来更新原型。编码器固定原型，最小化一致性
  损失（样本到其所属原型的马氏距离）。

与简单移动平均的本质区别：
  1. EM算法有E-step（软分配）：样本基于马氏距离被软分配到各原型，
     原型只更新属于自己的样本加权均值 → 自动让原型分开
  2. M-step更新均值+协方差+混合系数：协方差描述每个原型的"形状"，
     不同类协方差不同 → 后验概率计算更准确 → 原型更新更稳定
  3. 一致性损失用马氏距离（考虑协方差）：不是简单L2，而是加权距离

数学公式：
  E-step: γ(z_ik) = π_k * N(x_i|μ_k,Σ_k) / Σ_j π_j * N(x_i|μ_j,Σ_j)
  M-step: μ_k = Σ_i γ(z_ik)*x_i / Σ_i γ(z_ik)
          Σ_k = Σ_i γ(z_ik)*(x_i-μ_k)² / Σ_i γ(z_ik)  (对角协方差)
          π_k = Σ_i γ(z_ik) / N
  在线更新: μ_k = (1-α)*μ_k + α*batch_μ_k
"""
import torch
import torch.nn.functional as F
import math
from typing import Dict, List, Optional
import numpy as np
from sam2_dinov2_memo.sacd import (
    self_adaptive_category_discovery, force_kmeans_labels,
)


class GMMPrototype:
    """单个GMM组件（类原型）：均值+对角协方差+混合系数。

    用对角协方差简化计算（假设特征各维度独立），在高维空间中
    全协方差矩阵参数太多且容易过拟合，对角协方差是标准做法。
    """

    def __init__(self, label: int, feature_dim: int, ema_alpha: float = 0.1):
        self.label = label
        self.feature_dim = feature_dim
        self.ema_alpha = ema_alpha

        self.mean: Optional[torch.Tensor] = None
        self.cov: Optional[torch.Tensor] = None
        self.mix_coef: float = 1.0
        self.count: int = 0

        self.mean_sim: float = 0.0
        self.support_samples: List[torch.Tensor] = []

    def is_initialized(self) -> bool:
        return self.mean is not None

    def dispersion(self) -> float:
        """类内标准差 σ_k = sqrt(mean(diag(Σ_k)))。

        对角协方差下 diag(Σ_k) 即 self.cov，对 [D] 向量取均值再开方，
        供 push-away 的权重 w_k = 1/(1-σ_k+1e-6) 使用。
        """
        if not self.is_initialized() or self.cov is None:
            return 0.0
        return float(self.cov.clamp(min=0).mean().sqrt())

    def _gaussian_pdf(self, x: torch.Tensor) -> torch.Tensor:
        """计算样本x在该GMM组件下的概率密度（对角协方差）。

        Args:
            x: [N, D] 样本特征（已归一化）

        Returns:
            [N] 概率密度（未归一化）
        """
        if not self.is_initialized():
            return torch.zeros(x.shape[0], device=x.device)

        mean = self.mean.to(x.device)
        cov = self.cov.to(x.device)

        diff = x - mean.unsqueeze(0)
        cov_clamped = cov.clamp(min=1e-6)
        mahalanobis_sq = (diff ** 2 / cov_clamped.unsqueeze(0)).sum(dim=1)

        log_det = torch.log(cov_clamped).sum()
        log_pdf = -0.5 * mahalanobis_sq - 0.5 * log_det
        log_pdf = log_pdf - log_pdf.max()
        return torch.exp(log_pdf)

    def mahalanobis_distance(self, x: torch.Tensor) -> torch.Tensor:
        """计算样本到该原型的马氏距离（用于一致性损失）。

        Args:
            x: [N, D] 样本特征

        Returns:
            [N] 马氏距离
        """
        if not self.is_initialized():
            return torch.ones(x.shape[0], device=x.device) * 1e6
        mean = self.mean.to(x.device)
        cov = self.cov.to(x.device)
        diff = x - mean.unsqueeze(0)
        cov_clamped = cov.clamp(min=1e-6)
        mahalanobis_sq = (diff ** 2 / cov_clamped.unsqueeze(0)).sum(dim=1)
        return mahalanobis_sq.clamp(min=0).sqrt()

    def em_update(self, x: torch.Tensor, responsibilities: torch.Tensor,
                  attract_step: float = 0.02, core_sim: float = None):
        """M-step：用加权样本更新GMM参数（在线EMA）+ 原型吸引。

        Args:
            x: [N, D] 样本特征
            responsibilities: [N] 每个样本属于该组件的后验概率（γ(z_ik)）
            attract_step: 原型吸引步长（保持原型与特征均值对齐）
        """
        x = x.detach().cpu()
        responsibilities = responsibilities.detach().cpu()

        if core_sim is not None and self.is_initialized():
            sims = F.cosine_similarity(
                x, self.mean.detach().cpu().unsqueeze(0), dim=1)
            keep = sims >= core_sim
            if not bool(keep.any()):
                return
            x = x[keep]
            responsibilities = responsibilities[keep]

        total_weight = responsibilities.sum()
        if total_weight < 1e-6:
            return

        weighted_x = x * responsibilities.unsqueeze(1)
        batch_mean = weighted_x.sum(dim=0) / total_weight
        batch_mean_norm = F.normalize(batch_mean.unsqueeze(0), p=2, dim=1).squeeze(0)

        diff = x - batch_mean.unsqueeze(0)
        weighted_cov = (diff ** 2) * responsibilities.unsqueeze(1)
        batch_cov = weighted_cov.sum(dim=0) / total_weight
        batch_cov = batch_cov + 1e-6

        batch_pi = total_weight / x.shape[0]

        if not self.is_initialized():
            self.mean = batch_mean.detach().cpu()
            self.cov = batch_cov.detach().cpu()
            self.mix_coef = float(batch_pi)
            self.mean = F.normalize(self.mean.unsqueeze(0), p=2, dim=1).squeeze(0)
            self.cov = self.cov.clamp(min=1e-3)
        else:
            alpha = self.ema_alpha
            self_mean_cpu = self.mean.detach().cpu()
            new_mean = (1 - alpha) * self_mean_cpu + alpha * batch_mean.detach().cpu()

            new_mean_norm = F.normalize(new_mean.unsqueeze(0), p=2, dim=1).squeeze(0)

            if attract_step > 0:
                attract_direction = F.normalize((batch_mean_norm - new_mean_norm).unsqueeze(0), p=2, dim=1).squeeze(0)
                new_mean_norm = new_mean_norm + attract_step * attract_direction
                new_mean_norm = F.normalize(new_mean_norm.unsqueeze(0), p=2, dim=1).squeeze(0)
                original_norm = self.mean.detach().cpu().norm()
                new_mean = new_mean_norm.detach().cpu() * original_norm

            self.mean = new_mean.detach().cpu()
            self.cov = (1 - alpha) * self.cov.detach().cpu() + alpha * batch_cov.detach().cpu()
            self.mix_coef = (1 - alpha) * self.mix_coef + alpha * float(batch_pi)
            self.mean = F.normalize(self.mean.unsqueeze(0), p=2, dim=1).squeeze(0)
            self.cov = self.cov.clamp(min=1e-3)

        self.count += int(total_weight.item())

        if len(self.support_samples) < 20:
            top_idx = responsibilities.topk(min(5, len(responsibilities))).indices
            for idx in top_idx:
                self.support_samples.append(x[idx].detach().cpu())
            if len(self.support_samples) > 20:
                self.support_samples = self.support_samples[-20:]


class GMMPrototypeLibrary:
    """GMM原型库：已知/未知/背景三库管理，EM算法独立更新。

    核心流程（每个训练步）：
      1. E-step：对所有样本，计算属于每个GMM组件的后验概率（软分配）
      2. M-step：用加权样本更新每个组件的均值+协方差+混合系数
      3. 编码器损失：固定原型，最小化样本到其所属原型的马氏距离（一致性损失）

    这完全切断了"特征学习→K-means聚回"的恶性循环：原型用EM独立更新，
    编码器只负责让特征靠近原型，不负责移动原型。
    """

    def __init__(self, device, feature_dim: int = 512,
                 ema_alpha: float = 0.1,
                 min_known_samples: int = 5,
                 unknown_proto_enable: bool = True,
                 use_soft_assignment: bool = True,
                 cfg=None):
        self.device = device
        self.feature_dim = feature_dim
        self.ema_alpha = ema_alpha
        self.min_known_samples = min_known_samples
        self.unknown_proto_enable = unknown_proto_enable
        self.use_soft_assignment = use_soft_assignment
        self.use_mahalanobis = False
        self.attract_step = 0.02
        self.core_sim = float(getattr(cfg, 'CORE_SIM_THRESHOLD', 0.3))
        self.soft_assignment_warmup_steps = 200
        self.update_step_count = 0
        self.cfg = cfg

        self.known_protos: Dict[int, GMMPrototype] = {}
        self.unknown_protos: Dict[int, GMMPrototype] = {}
        self.background_protos: Dict[int, GMMPrototype] = {}

        self.known_buffer: Dict[int, List[torch.Tensor]] = {}
        self.unknown_buffer: List[torch.Tensor] = []
        self.unknown_score_buffer: List[float] = []
        self.unknown_conf_buffer: List[float] = []
        self.background_buffer: List[torch.Tensor] = []
        self.unknown_candidate_buffer: List[torch.Tensor] = []
        self.unknown_pending: List[dict] = []
        self.last_sacd_k = 0
        self.last_unknown_sim_stats = (0.0, 0.0, 0.0)
        self.last_pre_filter_stats = {'n': 0, 'keep': 0, 'k': 0.0, 'b': 0.0}
        self._sacd_flush_count = 0
        self._strategy_logged = False
        self._unknown_mean_compact = -1e9

        self._unknown_counter = 0
        self._bg_counter = 0
        self.bg_new_seeded = 0
        self.bg_merged = 0

        self.unknown_tentative: Dict[int, dict] = {}
        self._tent_id = 0
        self._flush_idx = 0
        self.background_tentative: Dict[int, dict] = {}
        self._bg_tent_id = 0
        self._bg_flush_idx = 0
        self.last_sacd_decisions: List[tuple] = []
        self._last_far_feats = None
        self._last_far_scores = None
        self._last_near_count = 0
        self._dump_idx = 0
        self._last_raw_feats = None
        self._last_raw_scores = None
        self._last_sacd_cands = None
        self._last_sacd_labels = None

    def e_step(self, x: torch.Tensor, library_type: str = 'known') -> torch.Tensor:
        """E-step：计算每个样本属于每个GMM组件的后验概率。

        Args:
            x: [N, D] 样本特征
            library_type: 'known' / 'unknown' / 'background'

        Returns:
            [N, K] 后验概率矩阵，K为该库中已初始化的原型数
        """
        if library_type == 'known':
            protos = self.known_protos
        elif library_type == 'unknown':
            protos = self.unknown_protos
        else:
            protos = self.background_protos

        initialized = [(lbl, p) for lbl, p in protos.items() if p.is_initialized()]
        if not initialized:
            return torch.zeros(x.shape[0], 0, device=x.device)

        labels = [lbl for lbl, _ in initialized]
        pdfs = []
        for _, proto in initialized:
            pdf = proto._gaussian_pdf(x)
            pdf = pdf * proto.mix_coef
            pdfs.append(pdf)

        pdf_matrix = torch.stack(pdfs, dim=1)
        responsibilities = pdf_matrix / pdf_matrix.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return responsibilities

    def update_known_em(self, features: torch.Tensor, labels: List[int],
                         global_step: int = 0):
        """用在线EM算法更新已知原型。

        两种模式：
        - 硬分配（use_soft_assignment=False 或 warmup阶段）：有标签，样本直接分配到对应类
        - 软分配（use_soft_assignment=True 且 warmup后）：EM的E-step，样本基于马氏距离软分配

        Warmup机制：训练初期（global_step < soft_assignment_warmup_steps）使用硬分配，
        避免原型未稳定时软分配导致错误更新。原型稳定后再切换到软分配，
        让异常样本被分配较低的责任度。

        Args:
            features: [N, D] 样本特征（已归一化）
            labels: [N] 每个样本的类标签
            global_step: 当前全局训练步数（用于warmup判断）
        """
        if features is None or len(features) == 0:
            return

        self.update_step_count += 1
        feats = features.detach()
        unique_labels = set(labels)

        for i, lbl in enumerate(labels):
            if lbl not in self.known_buffer:
                self.known_buffer[lbl] = []
            self.known_buffer[lbl].append(feats[i].cpu())

        for lbl in unique_labels:
            if lbl in self.known_protos and self.known_protos[lbl].is_initialized():
                class_mask = torch.tensor([l == lbl for l in labels], device=feats.device)
                class_feats = feats[class_mask]

                use_soft = (self.use_soft_assignment
                            and len(self.known_protos) > 1
                            and global_step >= self.soft_assignment_warmup_steps
                            and not bool(getattr(self.cfg, 'KNOWN_GT_HARD_ASSIGN', False)))
                if use_soft:
                    all_resp = self.e_step(class_feats, 'known')
                    proto_labels = [l for l, p in self.known_protos.items() if p.is_initialized()]
                    if lbl in proto_labels:
                        col_idx = proto_labels.index(lbl)
                        responsibilities = all_resp[:, col_idx]
                    else:
                        responsibilities = torch.ones(class_feats.shape[0], device=feats.device)
                else:
                    responsibilities = torch.ones(class_feats.shape[0], device=feats.device)

                self.known_protos[lbl].em_update(
                    class_feats, responsibilities,
                    attract_step=self.attract_step,
                    core_sim=self.core_sim
                )

            elif len(self.known_buffer.get(lbl, [])) >= self.min_known_samples:
                proto = GMMPrototype(lbl, self.feature_dim, self.ema_alpha)
                buf_feats = torch.stack(self.known_buffer[lbl]).to(feats.device)
                proto.mean = buf_feats.mean(dim=0).detach().cpu()
                proto.cov = buf_feats.var(dim=0).detach().cpu().clamp(min=1e-4)
                proto.mix_coef = 1.0 / max(len(self.known_protos) + 1, 1)
                proto.count = len(buf_feats)
                self.known_protos[lbl] = proto
                self.known_buffer[lbl] = []

    def update_unknown_em(self, features: torch.Tensor,
                           max_unknown_protos: int = 12,
                           new_proto_threshold: float = 0.6,
                           meta_scores=None, meta_conf=None):
        """未知原型：SACD 自适应发现新簇 + GMM-EM 软分配维护。

        设计初心（SACD）：先对未知提议进行收集（远离既有原型的"远点候选"
        进 unknown_candidate_buffer 跨 flush 累积），攒够 SACD_MIN_SAMPLES 后
        调用 SACD（Gap statistic + ARI 稳定性共识）自适应决定簇数 K*，
        为每个簇形成一个新原型；既有原型继续走 E-step 软分配 + M-step 加权
        EMA 维护。

        max_unknown_protos 是 SACD 的候选簇上界 K_max（k 扫描范围）；
        库规模由合并检查与外部去重共同控制。
        """
        if not self.unknown_proto_enable or features is None or len(features) == 0:
            return
        feats = features.detach().cpu()
        n_samples = feats.shape[0]
        self.last_sacd_k = 0
        self._last_raw_feats = feats
        if meta_scores is None:
            self._last_raw_scores = None
        else:
            _ms = (meta_scores.detach().cpu().numpy()
                   if torch.is_tensor(meta_scores) else np.asarray(meta_scores))
            self._last_raw_scores = _ms if _ms.shape[0] == n_samples else None
        self._last_sacd_cands = None
        self._last_sacd_labels = None

        sacd_min = int(getattr(self.cfg, 'SACD_MIN_SAMPLES', 30))
        n_boot = int(getattr(self.cfg, 'SACD_N_BOOTSTRAP', 10))
        n_runs = int(getattr(self.cfg, 'SACD_N_RUNS', 5))
        merge_sim = float(getattr(self.cfg, 'UNKNOWN_MERGE_SIM', 0.85))
        force_k = int(getattr(self.cfg, 'SACD_FORCE_K', -1))
        min_cluster_size = int(getattr(self.cfg, 'SACD_MIN_CLUSTER_SIZE', 5))
        incremental_enable = bool(getattr(self.cfg, 'UNKNOWN_INCREMENTAL_ENABLE', True))

        if not getattr(self, '_strategy_logged', False):
            self._strategy_logged = True
            print(f"[SACD-Strategy] force_k={force_k} "
                  f"incremental={incremental_enable} sacd_min={sacd_min} "
                  f"flush_count={self._sacd_flush_count}", flush=True)

        if len(self.unknown_protos) == 0:
            if n_samples < max(3, min_cluster_size):
                self.unknown_candidate_buffer.extend(feats.unbind(0))
                self._maybe_dump_sacd_snapshot(n_samples, n_samples)
                return
            self._rebuild_unknown_protos_by_sacd(
                feats, max_unknown_protos=max_unknown_protos,
                n_bootstrap=n_boot, n_runs=n_runs, min_gain=1,
                min_cluster_size=min_cluster_size,
                meta_scores=meta_scores, meta_conf=meta_conf)
            self._maybe_dump_sacd_snapshot(n_samples, n_samples)
            return

        initialized_protos = [(lbl, p) for lbl, p in self.unknown_protos.items() if p.is_initialized()]
        if not initialized_protos:
            return

        proto_means = torch.stack([p.mean for _, p in initialized_protos])
        proto_means_norm = F.normalize(proto_means, p=2, dim=1)
        feats_norm = F.normalize(feats, p=2, dim=1)
        sims = feats_norm @ proto_means_norm.T
        max_sims, _ = sims.max(dim=1)
        try:
            q = torch.quantile(max_sims, torch.tensor([0.1, 0.5, 0.9]))
            self.last_unknown_sim_stats = tuple(float(v) for v in q.tolist())
        except Exception:
            self.last_unknown_sim_stats = (0.0, 0.0, 0.0)
        new_proto_mask = max_sims < new_proto_threshold
        near_mask = ~new_proto_mask
        n_new_candidates = int(new_proto_mask.sum().item())
        near_feats = feats[near_mask] if near_mask.any() else feats[:0]
        if meta_scores is None:
            far_scores = None
        else:
            ms = (meta_scores.detach().cpu().numpy()
                  if torch.is_tensor(meta_scores) else np.asarray(meta_scores))
            far_scores = (ms[new_proto_mask.cpu().numpy()]
                          if ms.shape[0] == n_samples else None)
        self.last_sacd_decisions = []
        self._last_far_feats = feats[new_proto_mask]
        self._last_far_scores = far_scores
        self._last_near_count = int(near_feats.size(0))
        if n_new_candidates > 0:
            self.unknown_candidate_buffer.extend(feats[new_proto_mask].unbind(0))
            if bool(getattr(self.cfg, 'UNKNOWN_RECURRENCE_ENABLE', False)):
                self._flush_idx += 1
                n_prom = self.recurrence_promote_unknown(
                    feats[new_proto_mask], self._flush_idx, far_scores)
                if n_prom:
                    print(f"[Unknown-Recur] flush={self._flush_idx} promoted={n_prom} "
                          f"tentative={len(self.unknown_tentative)} "
                          f"protos={len(self.unknown_protos)}", flush=True)
        print(f"[Unknown-Collect] n={n_samples} n_far_candidates={n_new_candidates} "
              f"n_near={int(near_feats.size(0))} thr={new_proto_threshold} "
              f"max_sims_q(10/50/90)={self.last_unknown_sim_stats}", flush=True)

        self._sacd_flush_count += 1
        if force_k >= 0:
            self._rebuild_unknown_protos_by_sacd(
                feats, max_unknown_protos=max_unknown_protos,
                n_bootstrap=n_boot, n_runs=n_runs,
                min_gain=int(getattr(self.cfg, 'SACD_RECLUSTER_MIN_GAIN', 1)),
                min_cluster_size=min_cluster_size,
                meta_scores=meta_scores, meta_conf=meta_conf)
            return
        if incremental_enable:
            self._incremental_unknown_discovery(
                near_feats, meta_scores=meta_scores, meta_conf=meta_conf)

        force_cap = 2000
        if force_k < 0 and (len(self.unknown_candidate_buffer) >= max(sacd_min, 5)
                            or len(self.unknown_candidate_buffer) >= force_cap):
            cands = torch.stack(self.unknown_candidate_buffer)
            self._create_protos_by_sacd(
                cands, max_unknown_protos=max_unknown_protos,
                n_bootstrap=n_boot, n_runs=n_runs, merge_sim=merge_sim)

        all_protos = [(lbl, p) for lbl, p in self.unknown_protos.items() if p.is_initialized()]
        if len(all_protos) > 1:
            all_resp = (self.e_step(near_feats, 'unknown') if near_feats.size(0)
                        else torch.zeros(0, len(all_protos)))
        else:
            all_resp = (torch.ones(near_feats.size(0), 1) if near_feats.size(0)
                        else torch.zeros(0, 1))

        for col_idx, (lbl, proto) in enumerate(all_protos):
            responsibilities = all_resp[:, col_idx]
            if responsibilities.sum() > 1e-6:
                proto.em_update(near_feats, responsibilities,
                                attract_step=self.attract_step,
                                core_sim=self.core_sim)

        self.dedup_unknown_vs_unknown(
            threshold=float(getattr(self.cfg, 'UNKNOWN_MERGE_SIM', 0.90)))

        self._maybe_dump_sacd_snapshot(n_samples, n_new_candidates)

    def _maybe_dump_sacd_snapshot(self, n_samples, n_far):
        """每 flush 落一份 npz（SACD 聚类前原始特征 / 聚类输入+标签 / 决策 / 库）。

        及时存：逐 flush 即写（非训练末），以便训练中断后几乎完全可复用。
        仅在 cfg.UNKNOWN_DUMP_DIR 非空时生效。文件名用单调 self._dump_idx，
        绝不可用 self._flush_idx（无新远点的 flush 不递增，会覆盖前文件）。
        """
        dump_dir = str(getattr(self.cfg, 'UNKNOWN_DUMP_DIR', '') or '')
        if not dump_dir:
            return
        try:
            import os
            import time
            os.makedirs(dump_dir, exist_ok=True)
            self._dump_idx += 1

            def _as2d(x):
                if torch.is_tensor(x):
                    x = x.detach().cpu().numpy()
                return (np.asarray(x, dtype=np.float32)
                        if x is not None else np.zeros((0, self.feature_dim), np.float32))

            raw = _as2d(self._last_raw_feats)
            rs = self._last_raw_scores
            rs = (np.asarray(rs, dtype=np.float32) if rs is not None
                  else np.zeros((0,), np.float32))
            far = _as2d(self._last_far_feats)
            fs = self._last_far_scores
            fs = (np.asarray(fs, dtype=np.float32) if fs is not None
                  else np.zeros((0,), np.float32))
            cands = _as2d(self._last_sacd_cands)
            lbl = self._last_sacd_labels
            lbl = (np.asarray(lbl, dtype=np.int32) if lbl is not None
                   else np.zeros((0,), np.int32))
            means = ([p.mean.detach().cpu().numpy() for p in self.unknown_protos.values()
                      if p.is_initialized()] or [np.zeros(self.feature_dim, np.float32)])
            counts = ([int(p.count) for p in self.unknown_protos.values()
                       if p.is_initialized()] or [0])
            tent_counts = [int(t['count']) for t in self.unknown_tentative.values()] or [0]
            dec = np.asarray([str(tuple(d)) for d in self.last_sacd_decisions], dtype=object)
            np.savez_compressed(
                os.path.join(dump_dir, f"flush_{self._dump_idx:06d}.npz"),
                ts=np.array([time.time()]),
                n_samples=np.array([int(n_samples)]),
                n_far=np.array([int(n_far)]),
                n_near=np.array([int(self._last_near_count)]),
                sacd_k=np.array([int(self.last_sacd_k)]),
                raw_feats=raw, raw_scores=rs,
                far_feats=far, far_scores=fs,
                sacd_cands=cands, sacd_labels=lbl,
                decisions=dec,
                proto_means=np.asarray(means, dtype=np.float32),
                proto_counts=np.asarray(counts, dtype=np.int32),
                tent_counts=np.asarray(tent_counts, dtype=np.int32),
            )
        except Exception as e:
            print(f"[SACD-Dump-WARN] {e}", flush=True)

    def _max_sim_to_unknown(self, center: torch.Tensor) -> float:
        """新簇中心与既有未知原型的最大余弦相似度（用于合并检查）。"""
        centers = [p.mean for p in self.unknown_protos.values() if p.is_initialized()]
        if not centers:
            return 0.0
        centers_t = F.normalize(torch.stack(centers), p=2, dim=1)
        c = F.normalize(center.detach().cpu().unsqueeze(0), p=2, dim=1)
        return float((c @ centers_t.T).max().item())

    def _cluster_known_sim(self, fn_np, idx) -> float:
        """候选簇成员对已知库的平均最大余弦相似度（统一三维共用的 known 门）。

        用簇内**全体成员**（而非仅簇心）对已知库的 max-cos 平均值，能更诚实捕捉
        "这个簇其实只是已知类的一部分/跨类宽覆盖"——簇心可能因离群而被拉偏，成员
        均值更贴近真实归属。所有比较都在 L2 归一化特征空间做余弦，与 SACD 聚类几何
        一致（SACD 在标准化空间聚类，但库侧原生度量是余弦，二者在归一化特征上可比）。

        idx 支持布尔掩码或整型索引；fn_np 必须是已按行归一化的特征数组。
        """
        k_labels, k_protos = self.get_known_prototypes()
        if k_protos is None or len(k_protos) == 0:
            return 0.0
        k_protos = F.normalize(k_protos, dim=1)
        X = torch.from_numpy(np.asarray(fn_np, dtype=np.float32)[idx]).float()
        sims = X @ k_protos.T
        return float(sims.max(dim=1).values.mean().item())

    def _center_bg_sim(self, center: np.ndarray) -> float:
        """簇中心与背景库的最大余弦相似度（统一三维共用的背景门）。"""
        _bs_t = self.compute_similarity(
            torch.from_numpy(np.asarray(center, dtype=np.float32)).float().unsqueeze(0), 'background')
        if _bs_t.size(1):
            return float(_bs_t.max().item())
        return 0.0

    def _admit_unknown_cluster(self, fn_np, sel, center, n_c, score_arr,
                               existing_centers, nms_sim, min_support):
        """统一未知簇准入：support/compact/mean_score/known/bg/nms 六门。

        三条建库路径（rebuild / incremental / far-point create）共用同一组准入与阈值，
        拒绝原因可对齐统计；被拒样本由调用方写回 pending / 候选池，不丢失。
        返回 (ok, reason)。known 与 bg 阈值均从 config 读，已与 UK/BG_DEDUP_SIM 对齐到 0.90。
        """
        min_score = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_MIN_MEAN_SCORE', 0.55))
        min_compact = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_MIN_COMPACT', 0.15))
        max_known = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_MAX_KNOWN_SIM', 0.90))
        max_bg = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_MAX_BG_SIM', 0.90))
        if n_c < min_support:
            return False, f'support{n_c}'
        compact = float((fn_np[sel] @ center).mean())
        if compact < min_compact:
            return False, f'compact{compact:.2f}'
        mean_score = float(score_arr[sel].mean()) if score_arr is not None else 1.0
        if mean_score < min_score:
            return False, f'score{mean_score:.2f}'
        kmax = self._cluster_known_sim(fn_np, sel)
        if kmax >= max_known:
            return False, f'known{kmax:.2f}'
        bc = self._center_bg_sim(center)
        if bc >= max_bg:
            return False, f'bg{bc:.2f}'
        if existing_centers and max(float(np.dot(center, kc)) for kc in existing_centers) >= nms_sim:
            return False, 'nms'
        return True, 'ok'

    def _push_unknown_pending(self, feat, score=1.0, conf=0.0):
        """把未消费样本写入 unknown_pending, 受 UNKNOWN_PENDING_MAX 上限约束。"""
        max_pending = int(getattr(self.cfg, 'UNKNOWN_PENDING_MAX', 512))
        pending = list(getattr(self, 'unknown_pending', []) or [])
        tensor = feat if torch.is_tensor(feat) else torch.as_tensor(feat, dtype=torch.float32)
        tensor = tensor.detach().cpu().reshape(-1)
        if tensor.numel() != self.feature_dim:
            print(f"[Pending-DEGEN] drop pending numel={tensor.numel()} "
                  f"feature_dim={self.feature_dim}", flush=True)
            return
        pending.append({'feat': tensor, 'score': float(score), 'conf': float(conf)})
        self.unknown_pending = pending[-max_pending:]

    def recurrence_promote_unknown(self, feats, flush_idx, score_arr=None) -> int:
        """未知通道 "跨窗再现即升"（长尾稀类救援）。见 _recurrence_promote_core。"""
        return self._recurrence_promote_core('unknown', feats, flush_idx, score_arr)

    def recurrence_promote_background(self, feats, flush_idx, score_arr=None) -> int:
        """背景通道 "跨窗再现即升"（与未知本质相同，升出背景原型）。"""
        return self._recurrence_promote_core('background', feats, flush_idx, score_arr)

    def _recurrence_promote_core(self, channel, feats, flush_idx, score_arr):
        """跨窗"再现即升"共享核心（未知/背景同法，异在"升进哪个库/过哪几门"）。

        稀有模式每 flush 仅 1-2 点，达不到 support 门(min 8/10)被永久拒；同一模式的
        不同视角两两余弦常低于 mutual-kNN link(0.55)，union-find 永不连。改用
        running-mean attractor：新点只要与暂簇"当前均值"cos>=LINK(0.50)即并入，
        多视角逐步 accretion；跨 >=MIN_WINDOWS 窗且 count>=MIN_COUNT 才升为原型，
        一次性噪声(仅 1 窗)不升。解耦"准入(1)"与"升(再现)"。

        通道分岔：unknown 升过 known+bg+nms(对未知库)；background 升过 known+nms
        (对背景库)，bg-gate 恒真无意义故不用。返回本次 flush 升出的原型数。
        """
        if feats is None:
            return 0
        if channel == 'background':
            tent, protos = self.background_tentative, self.background_protos
            tid_name, cnt_name, fidx_name = '_bg_tent_id', '_bg_counter', '_bg_flush_idx'
            apply_bg_gate = False
        else:
            tent, protos = self.unknown_tentative, self.unknown_protos
            tid_name, cnt_name, fidx_name = '_tent_id', '_unknown_counter', '_flush_idx'
            apply_bg_gate = True

        arr = (feats.detach().cpu().numpy() if torch.is_tensor(feats)
               else np.asarray(feats))
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None]
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != self.feature_dim:
            return 0
        fn = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)
        M = fn.shape[0]
        if score_arr is None:
            sc = np.ones(M, dtype=np.float64)
        else:
            sc = np.asarray(score_arr, dtype=np.float64).reshape(-1)
            if sc.shape[0] != M:
                sc = np.ones(M, dtype=np.float64)

        link = float(getattr(self.cfg, 'UNKNOWN_RECURRENCE_LINK', 0.50))
        min_count = int(getattr(self.cfg, 'UNKNOWN_RECURRENCE_MIN_COUNT', 2))
        min_windows = int(getattr(self.cfg, 'UNKNOWN_RECURRENCE_MIN_WINDOWS', 2))
        cap = int(getattr(self.cfg, 'UNKNOWN_RECURRENCE_TENTATIVE_MAX', 8))
        lowconf_n = int(getattr(self.cfg, 'UNKNOWN_TENTATIVE_LOWCONF_COUNT', 8))
        max_known = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_MAX_KNOWN_SIM', 0.90))
        max_bg = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_MAX_BG_SIM', 0.90))
        nms_sim = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_NMS_SIM', 0.90))
        setattr(self, fidx_name, int(flush_idx))

        for i in range(M):
            x = fn[i]
            best_tid, best_sim = -1, -1.0
            for tid, t in tent.items():
                mean = t['sum'] / (t['count'] + 1e-8)
                nn = float(np.linalg.norm(mean))
                if nn < 1e-8:
                    continue
                s = float((mean / nn) @ x)
                if s > best_sim:
                    best_sim, best_tid = s, tid
            if best_tid >= 0 and best_sim >= link:
                t = tent[best_tid]
                t['sum'] = t['sum'] + x
                t['count'] += 1
                t['windows'].add(int(flush_idx))
                t['score_sum'] += float(sc[i])
                t['score_n'] += 1
            else:
                tid = getattr(self, tid_name)
                setattr(self, tid_name, tid + 1)
                tent[tid] = {
                    'sum': x.astype(np.float64).copy(),
                    'count': 1,
                    'windows': {int(flush_idx)},
                    'score_sum': float(sc[i]),
                    'score_n': 1,
                }

        centers = [p.mean for p in protos.values() if p.is_initialized()]
        centers_n = F.normalize(torch.stack(centers), p=2, dim=1) if centers else None

        promoted = 0
        to_remove = []
        for tid, t in list(tent.items()):
            if t['count'] < min_count or len(t['windows']) < min_windows:
                continue
            mean = t['sum'] / (t['count'] + 1e-8)
            nn = float(np.linalg.norm(mean))
            if nn < 1e-8:
                to_remove.append(tid)
                continue
            mean = (mean / nn).astype(np.float32)
            if self._cluster_known_sim(mean[None], [0]) >= max_known:
                to_remove.append(tid)
                continue
            if apply_bg_gate and self._center_bg_sim(mean) >= max_bg:
                to_remove.append(tid)
                continue
            if centers_n is not None:
                v = F.normalize(torch.from_numpy(mean).unsqueeze(0), p=2, dim=1)
                if float((v @ centers_n.T).max()) >= nms_sim:
                    to_remove.append(tid)
                    continue
            proto = GMMPrototype(label=getattr(self, cnt_name),
                                 feature_dim=self.feature_dim,
                                 ema_alpha=self.ema_alpha)
            proto.mean = torch.from_numpy(mean.copy())
            proto.cov = torch.ones(self.feature_dim, dtype=torch.float32) * 0.1
            proto.count = int(t['count'])
            proto.mix_coef = 1.0 / (len(protos) + 1)
            proto.mean_sim = float(t['score_sum'] / max(1, t['score_n']))
            proto.low_confidence = bool(t['count'] < lowconf_n)
            cid = getattr(self, cnt_name)
            protos[cid] = proto
            setattr(self, cnt_name, cid + 1)
            to_remove.append(tid)
            promoted += 1
        for tid in to_remove:
            tent.pop(tid, None)

        if cap > 0 and len(tent) > cap:
            order = sorted(tent.items(), key=lambda kv: (-kv[1]['count'], kv[0]))
            keep = {tid: t for tid, t in order[:cap]}
            tent.clear()
            tent.update(keep)

        return promoted

    def _incremental_unknown_discovery(self, feats: torch.Tensor,
                                       meta_scores=None, meta_conf=None) -> int:
        """增量未知发现：旧原型吸收近样本，剩余 novel 做平均连接聚类补新簇。

        关键机制：
          1) 旧原型在线 EMA（不是只更新局部 centers），吸收后立即改变库；
          2) 支持数不足/暂被拒的样本不丢弃，进 unknown_pending 池，跨 flush 累积；
          3) 只增不删，规模由 SACD 聚类与去重（merge/UK）控制，不设硬上限。
        """
        if feats is None:
            return 0
        feats_np = feats.detach().cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(feats_np)):
            return 0
        if feats_np.ndim != 2 or feats_np.shape[1] != self.feature_dim:
            print(f"[UInc-DEGEN] skip flush feats_np.shape={feats_np.shape} "
                  f"feature_dim={self.feature_dim}", flush=True)
            return 0
        fn_new = feats_np / (np.linalg.norm(feats_np, axis=1, keepdims=True) + 1e-8)
        n_new = len(fn_new)
        score_new = (np.asarray(meta_scores, dtype=np.float32)
                     if meta_scores is not None and len(meta_scores) == n_new
                     else np.ones(n_new, dtype=np.float32))
        conf_new = (np.asarray(meta_conf, dtype=np.float32)
                    if meta_conf is not None and len(meta_conf) == n_new
                    else np.zeros(n_new, dtype=np.float32))

        max_pending = int(getattr(self.cfg, 'UNKNOWN_PENDING_MAX', 512))
        pending = list(getattr(self, 'unknown_pending', []) or [])
        _fant = [p for p in pending if np.asarray(p['feat']).reshape(-1).size == self.feature_dim]
        if len(_fant) != len(pending):
            print(f"[Pending-DEGEN] drop {len(pending)-len(_fant)}/{len(pending)} "
                  f"pending numels=", sorted({int(np.asarray(p['feat']).reshape(-1).size) for p in pending}),
                  flush=True)
        pending = _fant
        if pending:
            p_feats = np.stack([np.asarray(p['feat'], dtype=np.float32).reshape(-1) for p in pending])
            p_scores = np.asarray([p['score'] for p in pending], dtype=np.float32)
            p_confs = np.asarray([p['conf'] for p in pending], dtype=np.float32)
            fn = np.concatenate([p_feats, fn_new], axis=0)
            fn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-8)
            score_arr = np.concatenate([p_scores, score_new], axis=0)
            conf_arr = np.concatenate([p_confs, conf_new], axis=0)
        else:
            fn, score_arr, conf_arr = fn_new, score_new, conf_new

        if len(fn) < 3:
            self.unknown_pending = (
                [{'feat': torch.from_numpy(np.asarray(fn[i]).reshape(-1)),
                  'score': float(score_arr[i]),
                  'conf': float(conf_arr[i])} for i in range(len(fn))])[-max_pending:]
            return 0

        assign_sim = float(getattr(self.cfg, 'UNKNOWN_ASSIGN_SIM', 0.80))
        link_sim = float(getattr(self.cfg, 'UNKNOWN_LINK_SIM', 0.85))
        link_topk = int(getattr(self.cfg, 'UNKNOWN_LINK_TOPK', 3))
        link_floor = float(getattr(self.cfg, 'UNKNOWN_LINK_FLOOR', 0.55))
        min_support = int(getattr(self.cfg, 'UNKNOWN_INCREMENTAL_MIN_SUPPORT', 8))
        nms_sim = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_NMS_SIM', 0.90))

        olds = [(lbl, p) for lbl, p in self.unknown_protos.items() if p.is_initialized()]
        centers = [np.asarray(p.mean.detach().cpu().numpy(), dtype=np.float32) for _, p in olds]
        centers = [c / (np.linalg.norm(c) + 1e-8) for c in centers]
        counts = [max(1, int(p.count)) for _, p in olds]
        novel = []
        absorbed = 0
        for i in np.argsort(-score_arr):
            if centers:
                sims = np.asarray([float(fn[i] @ c) for c in centers])
                j = int(np.argmax(sims))
                if sims[j] >= assign_sim:
                    p = olds[j][1]
                    cnt = max(1, int(p.count))
                    m = np.asarray(p.mean.detach().cpu().numpy(), dtype=np.float32)
                    m = (m * cnt + fn[i]) / (cnt + 1)
                    m = m / (np.linalg.norm(m) + 1e-8)
                    p.mean = torch.from_numpy(m).to(p.mean.dtype)
                    p.count = cnt + 1
                    counts[j] = cnt + 1
                    centers[j] = m
                    absorbed += 1
                    continue
            novel.append(i)

        if not novel:
            cand_centers, cand_members = [], []
        else:
            Xn = fn[np.asarray(novel)]
            Sim = Xn @ Xn.T
            m = len(novel)
            parent = list(range(m))

            def _find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for i in range(m):
                for j in range(i + 1, m):
                    if Sim[i, j] >= link_sim:
                        ri, rj = _find(i), _find(j)
                        if ri != rj:
                            parent[rj] = ri
            if link_topk > 0:
                np.fill_diagonal(Sim, -np.inf)
                kk = min(link_topk, m - 1)
                knn = np.argsort(-Sim, axis=1)[:, :kk] if kk > 0 else np.zeros((m, 0), dtype=int)
                for i in range(m):
                    for j in knn[i]:
                        j = int(j)
                        if Sim[i, j] < link_floor:
                            continue
                        if i not in knn[j]:
                            continue
                        ri, rj = _find(i), _find(j)
                        if ri != rj:
                            parent[rj] = ri
            groups = {}
            for i in range(m):
                groups.setdefault(_find(i), []).append(i)
            cand_members = [np.asarray(members) for members in groups.values()]
            cand_centers = []
            for members in cand_members:
                c = Xn[members].mean(axis=0)
                cand_centers.append(c / (np.linalg.norm(c) + 1e-8))

        force_k = int(getattr(self.cfg, 'SACD_FORCE_K', -1))
        added, rejected = 0, []
        pending_idx = []
        for c, members in zip(cand_centers, cand_members):
            n_c = len(members)
            idx = np.asarray(members)
            sel = np.asarray(novel)[idx]
            if force_k >= 0:
                pending_idx.extend(novel[i] for i in idx)
                rejected.append((n_c, 'fixedk')); continue
            ok, reason = self._admit_unknown_cluster(fn, sel, c, n_c, score_arr, centers, nms_sim, min_support)
            if not ok:
                rejected.append((n_c, reason)); pending_idx.extend(novel[i] for i in idx); continue
            proto = GMMPrototype(self._unknown_counter, self.feature_dim, self.ema_alpha)
            proto.mean = F.normalize(torch.from_numpy(c).unsqueeze(0), p=2, dim=1).squeeze(0)
            proto.cov = torch.ones(self.feature_dim) * 0.1
            proto.mix_coef = 1.0 / (len(self.unknown_protos) + added + 1)
            proto.count = n_c
            self.unknown_protos[self._unknown_counter] = proto
            self._unknown_counter += 1
            centers.append(c)
            added += 1

        pending_idx = sorted(set(int(i) for i in pending_idx))
        self.unknown_pending = (
            [{'feat': torch.from_numpy(np.asarray(fn[i]).reshape(-1)),
              'score': float(score_arr[i]),
              'conf': float(conf_arr[i])} for i in pending_idx])[-max_pending:]
        print(f"[UInc] absorbed={absorbed} novel={len(novel)} added={added} "
              f"pend={len(self.unknown_pending)} rejected={rejected} "
              f"total={len(self.unknown_protos)}", flush=True)
        return added

    def _rebuild_unknown_protos_by_sacd(self, feats: torch.Tensor,
                                        max_unknown_protos: int = 12,
                                        n_bootstrap: int = 10, n_runs: int = 5,
                                        min_gain: int = 1,
                                        min_cluster_size: int = 5,
                                        meta_scores=None, meta_conf=None) -> bool:
        """对"整个未知缓冲"做 SACD，并在 K* 增长时原子替换未知原型库。

        调用时机：
        - 未知库为空时的首次建库(情况1);
        - Fixed-K 消融(SACD_FORCE_K>=0)下把库强制收敛到 K 个原型。
        库非空且非消融时不再整库重建, 之后一律走增量(candidate 池聚出新簇 + 增量吸收)。

        与 `_create_protos_by_sacd` 的区别：
        - 不看单个簇中心与旧原型的 cosine（旧原型本身就是宽簇，会把新簇全部
          合并掉），而是直接按 SACD 的 K* 重建；
        - 小于 min_cluster_size 的簇丢弃，避免噪声簇。
        """
        if feats is None or len(feats) < 3:
            return False
        feats_np = feats.detach().cpu().numpy()
        if not np.all(np.isfinite(feats_np)):
            return False
        _norm = str(getattr(self.cfg, 'SACD_NORM_SPACE', 'l2'))
        k_star, labels = self_adaptive_category_discovery(
            feats_np, k_max=int(max_unknown_protos),
            n_bootstrap=int(n_bootstrap), n_runs=int(n_runs),
            scan_max=int(getattr(self.cfg, 'SACD_SCAN_MAX_SAMPLES', 512)), norm=_norm)
        _force_k = int(getattr(self.cfg, 'SACD_FORCE_K', -1))
        if _force_k >= 0:
            k_star = _force_k
            labels = force_kmeans_labels(feats_np, _force_k, norm=_norm)
        self.last_sacd_k = int(k_star)
        self._last_sacd_cands = feats_np.astype(np.float32, copy=False)
        self._last_sacd_labels = np.asarray(labels, dtype=np.int32)
        if k_star < 1:
            return False
        n_existing = len([p for p in self.unknown_protos.values() if p.is_initialized()])
        sizes = [int((labels == c).sum()) for c in range(k_star)]
        print(f"[SACD-Rebuild] k*={k_star} existing={n_existing} sizes={sizes}", flush=True)

        new_protos: Dict[int, GMMPrototype] = {}
        fn = feats_np / (np.linalg.norm(feats_np, axis=1, keepdims=True) + 1e-8)
        score_arr = None
        if meta_scores is not None and len(meta_scores) == len(feats_np):
            score_arr = np.asarray(meta_scores, dtype=np.float32)
        nms_sim = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_NMS_SIM', 0.90))
        cand = []
        for c in range(k_star):
            idx = labels == c
            n_c = int(idx.sum())
            if n_c < 1:
                continue
            center = feats_np[idx].mean(axis=0)
            center = center / (np.linalg.norm(center) + 1e-8)
            compact = float((fn[idx] @ center).mean())
            mean_score = float(score_arr[idx].mean()) if score_arr is not None else 1.0
            cand.append((c, idx, n_c, center, compact, mean_score))
        cand.sort(key=lambda t: (t[2], t[4], t[5], t[0]), reverse=True)

        kept, rejected = [], []
        kept_centers = []
        for c, idx, n_c, center, compact, mean_score in cand:
            ok, reason = self._admit_unknown_cluster(
                fn, idx, center, n_c, score_arr, kept_centers, nms_sim,
                max(1, int(min_cluster_size)))
            if not ok:
                rejected.append((c, n_c, reason)); continue
            kept_centers.append(center)
            proto = GMMPrototype(self._unknown_counter, self.feature_dim, self.ema_alpha)
            proto.mean = F.normalize(torch.from_numpy(center).unsqueeze(0), p=2, dim=1).squeeze(0)
            proto.cov = torch.ones(self.feature_dim) * 0.1
            proto.mix_coef = 1.0 / (k_star + 1)
            proto.count = n_c
            new_protos[self._unknown_counter] = proto
            self._unknown_counter += 1
            kept.append((c, n_c, round(mean_score, 3), round(compact, 3), reason))
        print(f"[SACD-Admit] kept={kept} rejected={rejected}", flush=True)
        if len(new_protos) == 0:
            return False
        n_new = len(new_protos)
        _new_comp = float(np.mean([t[3] for t in kept])) if kept else 0.0
        _old_comp = float(getattr(self, '_unknown_mean_compact', -1e9))
        if n_new <= n_existing and _new_comp + 0.02 < _old_comp:
            print(f"[SACD-Rebuild] skip: K* {n_existing}->{n_new} compact "
                  f"{_old_comp:.3f}->{_new_comp:.3f} 明显劣化, 保留旧库", flush=True)
            return False
        self.unknown_protos = new_protos
        self._unknown_mean_compact = _new_comp
        print(f"[SACD-Rebuild] replace {n_existing}->{n_new} (k*={k_star}, "
              f"mean_compact={_new_comp:.3f})", flush=True)
        self.unknown_candidate_buffer = []
        return True

    def _create_protos_by_sacd(self, feats: torch.Tensor,
                               max_unknown_protos: int = 12,
                               n_bootstrap: int = 10, n_runs: int = 5,
                               merge_sim: float = 0.85) -> int:
        """SACD 聚类 feats -> 为每个簇建一个未知原型（含与既有原型的合并检查）。

        返回新建原型数。SACD 在 [1, K_max] 内由 Gap+稳定性共识选 K*：
        无结构时 K*=1，若该单簇中心与既有原型过近则被合并跳过，不产生噪声原型。
        """
        if feats is None or len(feats) < 3:
            return 0
        feats_np = feats.detach().cpu().numpy()
        if not np.all(np.isfinite(feats_np)):
            return 0
        if feats_np.ndim != 2 or feats_np.shape[1] != self.feature_dim:
            print(f"[SACD-Create-DEGEN] skip cands feats_np.shape={feats_np.shape} "
                  f"feature_dim={self.feature_dim}", flush=True)
            return 0
        _norm = str(getattr(self.cfg, 'SACD_NORM_SPACE', 'l2'))
        k_star, labels = self_adaptive_category_discovery(
            feats_np, k_max=int(max_unknown_protos),
            n_bootstrap=int(n_bootstrap), n_runs=int(n_runs),
            scan_max=int(getattr(self.cfg, 'SACD_SCAN_MAX_SAMPLES', 512)), norm=_norm)
        _force_k = int(getattr(self.cfg, 'SACD_FORCE_K', -1))
        if _force_k >= 0:
            k_star = _force_k
            labels = force_kmeans_labels(feats_np, _force_k, norm=_norm)
        self.last_sacd_k = int(k_star)
        self._last_sacd_cands = feats_np.astype(np.float32, copy=False)
        self._last_sacd_labels = np.asarray(labels, dtype=np.int32)
        if k_star < 1:
            return 0
        nms_sim = float(getattr(self.cfg, 'UNKNOWN_CLUSTER_NMS_SIM', 0.90))
        min_support = int(getattr(self.cfg, 'UNKNOWN_INCREMENTAL_MIN_SUPPORT', 8))
        fn_c = feats_np / (np.linalg.norm(feats_np, axis=1, keepdims=True) + 1e-8)
        cand = []
        for c in range(k_star):
            idx = labels == c
            n_c = int(idx.sum())
            if n_c < 1:
                continue
            center = feats_np[idx].mean(axis=0)
            center = center / (np.linalg.norm(center) + 1e-8)
            compact = float((fn_c[idx] @ center).mean())
            cand.append((c, idx, n_c, center, compact))
        cand.sort(key=lambda t: (t[2], t[4], t[0]), reverse=True)
        kept_centers = []
        n_created = 0
        decisions = []
        rejected_feats = []
        for c, idx, n_c, center, compact in cand:
            _c_sim = float(self._max_sim_to_unknown(torch.from_numpy(center)))
            if _c_sim > merge_sim:
                decisions.append((c, n_c, round(_c_sim, 3), round(compact, 3), 'merge'))
                rejected_feats.extend(feats_np[j] for j in np.flatnonzero(idx))
                continue
            ok, reason = self._admit_unknown_cluster(
                fn_c, idx, center, n_c, None, kept_centers, nms_sim, min_support)
            if not ok:
                decisions.append((c, n_c, round(_c_sim, 3), round(compact, 3), reason))
                rejected_feats.extend(feats_np[j] for j in np.flatnonzero(idx))
                continue
            kept_centers.append(center)
            proto = GMMPrototype(self._unknown_counter, self.feature_dim, self.ema_alpha)
            proto.mean = F.normalize(torch.from_numpy(center).unsqueeze(0), p=2, dim=1).squeeze(0)
            proto.cov = torch.ones(self.feature_dim) * 0.1
            proto.mix_coef = 1.0 / (len(self.unknown_protos) + 1)
            proto.count = n_c
            self.unknown_protos[self._unknown_counter] = proto
            self._unknown_counter += 1
            n_created += 1
            decisions.append((c, n_c, round(_c_sim, 3), round(compact, 3), 'new'))
        self.last_sacd_decisions = list(decisions)
        if n_created > 0:
            for _rf in rejected_feats:
                self._push_unknown_pending(torch.from_numpy(_rf), 1.0, 0.0)
            self.unknown_candidate_buffer = []
        print(f"[SACD-Create] k*={k_star} n_new={n_created} "
              f"committed={n_created > 0} pool_left={len(self.unknown_candidate_buffer)} "
              f"decisions={decisions}", flush=True)
        return n_created

    def _cluster_cosine(self, feats: torch.Tensor, threshold: float):
        """按余弦相似度阈值聚类：从一个离群种子出发，逐步把 cos>=threshold 的样本并入同一簇。"""
        n = feats.shape[0]
        if n == 0:
            return []
        fn = F.normalize(feats, p=2, dim=1)
        assigned = [False] * n
        clusters: List[List[int]] = []
        for i in range(n):
            if assigned[i]:
                continue
            clu = [i]
            assigned[i] = True
            changed = True
            while changed:
                changed = False
                center = F.normalize(fn[clu].mean(dim=0, keepdim=True), p=2, dim=1)
                for j in range(n):
                    if assigned[j]:
                        continue
                    if float((fn[j:j + 1] @ center.T).item()) >= threshold:
                        clu.append(j)
                        assigned[j] = True
                        changed = True
            clusters.append(clu)
        return clusters

    def update_background_em(self, features: torch.Tensor):
        """背景原型用完整 GMM-EM 更新，支持无限增长（去掉 max_bg_protos 上限）。

        流程：
          1. 库空 → 用首批样本初始化第一个原型。
          2. 离群播种：与所有背景原型 max cos < BG_NEW_MODE_SIM 的样本按余弦阈值聚类，
             支持数 >= BG_NEW_MODE_MIN_SUPPORT 的簇播种新 GMMPrototype（只增不删）。
          3. E-step 软分配 + M-step 加权更新。
          4. 冗余合并：中心 cos >= BG_MERGE_SIM 的近重复原型按 count 加权合并。
        """
        if features is None or len(features) == 0:
            self.bg_new_seeded = 0
            self.bg_merged = 0
            return
        self.bg_new_seeded = 0
        self.bg_merged = 0
        feats = features.detach().cpu()
        n_samples = feats.shape[0]

        new_mode_sim = float(getattr(self.cfg, 'BG_NEW_MODE_SIM', 0.5)) if self.cfg else 0.5
        min_support = int(getattr(self.cfg, 'BG_NEW_MODE_MIN_SUPPORT', 10)) if self.cfg else 10
        merge_sim = float(getattr(self.cfg, 'BG_MERGE_SIM', 0.85)) if self.cfg else 0.85

        if len(self.background_protos) == 0:
            clusters = self._cluster_cosine(feats, new_mode_sim)
            seeded = [c for c in clusters if len(c) >= min_support]
            if seeded:
                for clu in seeded:
                    cmean = F.normalize(feats[clu].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
                    proto = GMMPrototype(self._bg_counter, self.feature_dim, self.ema_alpha)
                    proto.mean = cmean.detach().cpu()
                    proto.cov = torch.ones(self.feature_dim) * 0.1
                    proto.mix_coef = len(clu) / n_samples
                    proto.count = len(clu)
                    self.background_protos[self._bg_counter] = proto
                    self._bg_counter += 1
                    self.bg_new_seeded += 1
            else:
                proto = GMMPrototype(self._bg_counter, self.feature_dim, self.ema_alpha)
                proto.em_update(feats, torch.ones(n_samples))
                self.background_protos[self._bg_counter] = proto
                self._bg_counter += 1
                self.bg_new_seeded += 1
            return

        initialized = [(lbl, p) for lbl, p in self.background_protos.items() if p.is_initialized()]
        if not initialized:
            return

        proto_means_norm = F.normalize(torch.stack([p.mean for _, p in initialized]), p=2, dim=1)
        feats_norm = F.normalize(feats, p=2, dim=1)
        max_sims = (feats_norm @ proto_means_norm.T).max(dim=1)[0]
        outlier_mask = max_sims < new_mode_sim
        outlier_feats = feats[outlier_mask]
        if (outlier_feats.size(0) > 0
                and bool(getattr(self.cfg, 'UNKNOWN_RECURRENCE_ENABLE', False))):
            self._bg_flush_idx += 1
            n_bg_prom = self.recurrence_promote_background(
                outlier_feats, self._bg_flush_idx)
            if n_bg_prom:
                print(f"[BG-Recur] flush={self._bg_flush_idx} promoted={n_bg_prom} "
                      f"tentative={len(self.background_tentative)} "
                      f"protos={len(self.background_protos)}", flush=True)
        if int(outlier_mask.sum()) >= min_support:
            for clu in self._cluster_cosine(outlier_feats, new_mode_sim):
                if len(clu) < min_support:
                    continue
                cmean = F.normalize(outlier_feats[clu].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
                csim = (cmean.unsqueeze(0) @ proto_means_norm.T).max(dim=1)[0]
                if float(csim) >= merge_sim:
                    continue
                proto = GMMPrototype(self._bg_counter, self.feature_dim, self.ema_alpha)
                proto.mean = cmean.detach().cpu()
                proto.cov = torch.ones(self.feature_dim) * 0.1
                proto.mix_coef = len(clu) / n_samples
                proto.count = len(clu)
                self.background_protos[self._bg_counter] = proto
                self._bg_counter += 1
                self.bg_new_seeded += 1

        all_protos = [(lbl, p) for lbl, p in self.background_protos.items() if p.is_initialized()]
        if len(all_protos) > 1:
            all_resp = self.e_step(feats, 'background')
        else:
            all_resp = torch.ones(n_samples, 1)

        for col_idx, (lbl, proto) in enumerate(all_protos):
            responsibilities = all_resp[:, col_idx]
            if responsibilities.sum() > 1e-6:
                proto.em_update(feats, responsibilities)

        self.bg_merged += self.merge_background(threshold=merge_sim)

    def merge_background(self, threshold: float = 0.85):
        """合并中心 cos >= threshold 的近重复背景原型，按 count 加权合并 mean/cov/mix_coef。

        保持"一个外观一个原型"而非碎成噪声。合并后重建 background_protos（保留组内最小 label，
        保证唯一）；返回合并次数（用于可观测日志）。
        """
        initialized = sorted(self.background_protos.items(), key=lambda kv: kv[0])
        protos = [p for _, p in initialized if p.is_initialized()]
        n = len(protos)
        if n < 2:
            return 0
        means = F.normalize(torch.stack([p.mean.detach().cpu() for p in protos]), p=2, dim=1)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        sim = means @ means.T
        for i in range(n):
            for j in range(i + 1, n):
                if float(sim[i, j].item()) >= threshold:
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        parent[ra] = rb

        groups: Dict[int, List[GMMPrototype]] = {}
        for i, p in enumerate(protos):
            groups.setdefault(find(i), []).append(p)
        if len(groups) == n:
            return 0

        new_protos: Dict[int, GMMPrototype] = {}
        for group in groups.values():
            if len(group) == 1:
                new_protos[group[0].label] = group[0]
                continue
            total = sum(p.count for p in group) or 1
            w = [p.count / total for p in group]
            mean = sum((p.mean.detach().cpu() * w[i]) for i, p in enumerate(group))
            mean = F.normalize(mean.unsqueeze(0), p=2, dim=1).squeeze(0)
            cov = sum((p.cov.detach().cpu() * w[i]) for i, p in enumerate(group))
            mix_coef = sum(p.mix_coef * w[i] for i, p in enumerate(group))
            proto = GMMPrototype(group[0].label, self.feature_dim, self.ema_alpha)
            proto.mean = mean.detach().cpu()
            proto.cov = cov.clamp(min=1e-3).detach().cpu()
            proto.mix_coef = float(mix_coef)
            proto.count = int(total)
            new_protos[group[0].label] = proto
        self.background_protos = new_protos
        return n - len(groups)

    def compute_similarity(self, features: torch.Tensor, library_type: str = 'known',
                           use_mahalanobis: bool = False):
        """计算样本与各类原型的相似度（兼容原接口：只返回相似度矩阵）。

        Args:
            use_mahalanobis: True 使用马氏距离，False 使用余弦相似度

        Returns:
            sim_matrix: [N, K] 相似度矩阵（无原型时返回[N, 0]空张量）
        """
        labels, sim = self.compute_similarity_with_labels(features, library_type, use_mahalanobis)
        if sim is None:
            return torch.zeros(features.shape[0], 0, device=features.device)
        return sim

    def compute_similarity_with_labels(self, features: torch.Tensor, library_type: str = 'known',
                                        use_mahalanobis: bool = False):
        """计算样本与各类原型的相似度，同时返回标签。

        Args:
            features: [N, D] 样本特征
            library_type: 'known' / 'unknown' / 'background'
            use_mahalanobis: True 使用马氏距离（考虑协方差），False 使用余弦相似度

        Returns:
            labels: 类标签列表
            sim_matrix: [N, K] 相似度矩阵
        """
        if library_type == 'known':
            protos = self.known_protos
        elif library_type == 'unknown':
            protos = self.unknown_protos
        else:
            protos = self.background_protos

        labels = []
        proto_list = []
        for lbl, proto in protos.items():
            if proto.is_initialized():
                labels.append(lbl)
                proto_list.append(proto)

        if not proto_list:
            return None, None

        if use_mahalanobis:
            sims = []
            for proto in proto_list:
                dist_sq = proto.mahalanobis_distance(features) ** 2
                _d = proto.mean.numel()
                temp = max(float(proto.cov.mean().item()), 0.05) * _d
                sim = torch.exp(-dist_sq / (2 * temp))
                sims.append(sim)
            sim = torch.stack(sims, dim=1)
        else:
            centers = torch.stack([p.mean.detach().cpu() for p in proto_list]).to(features.device)
            _mu = None
            if bool(getattr(self.cfg, 'PROTO_CENTER_SIM', False)):
                _ref = {int(l): p for l, p in self.known_protos.items() if p.is_initialized()}
                if len(_ref) >= 2:
                    _mu = torch.stack([p.mean.detach().cpu() for p in _ref.values()]).mean(
                        dim=0, keepdim=True).to(features.device)
            if _mu is not None:
                centers = centers - _mu
                feats_in = features - _mu
            else:
                feats_in = features
            centers = F.normalize(centers, p=2, dim=1)
            if bool(getattr(self.cfg, 'PROTO_DECORR', False)) and library_type == 'known':
                _ceil = int(getattr(self.cfg, 'ROUTER_OLD_CLASS_CEIL', 20))
                _old = [i for i, l in enumerate(labels) if int(l) < _ceil]
                _new = [i for i, l in enumerate(labels) if int(l) >= _ceil]
                if _old and _new:
                    _O = F.normalize(centers[_old], p=2, dim=1)
                    _Pn = centers[_new]
                    _proj = (_Pn @ _O.T) @ _O
                    centers = centers.clone()
                    centers[_new] = F.normalize(_Pn - _proj, p=2, dim=1)
            feats_norm = F.normalize(feats_in, p=2, dim=1)
            sim = feats_norm @ centers.T
        return labels, sim

    def consistency_loss(self, features: torch.Tensor, labels: List[int]) -> torch.Tensor:
        """计算一致性损失：样本到其所属原型的马氏距离均值。

        编码器一致性损失：固定原型，让特征靠近其所属原型。
        使用马氏距离：协方差大的维度权重低，协方差小的维度权重高。

        Args:
            features: [N, D] 样本特征
            labels: [N] 类标签

        Returns:
            标量损失
        """
        if features is None or len(features) == 0:
            return torch.tensor(0.0, device=features.device if features is not None else 'cpu')

        total_dist = torch.tensor(0.0, device=features.device)
        n_valid = 0

        for i, lbl in enumerate(labels):
            if lbl in self.known_protos and self.known_protos[lbl].is_initialized():
                dist = self.known_protos[lbl].mahalanobis_distance(features[i:i+1])
                total_dist = total_dist + dist.mean()
                n_valid += 1

        if n_valid == 0:
            return torch.tensor(0.0, device=features.device)
        return total_dist / n_valid

    @property
    def known_library(self):
        result = []
        for lbl, proto in self.known_protos.items():
            if proto.is_initialized():
                result.append((lbl, proto.mean, proto.mean_sim, 0.0, proto.support_samples))
        return result

    @property
    def unknown_library(self):
        result = []
        for lbl, proto in self.unknown_protos.items():
            if proto.is_initialized():
                result.append((lbl, proto.mean, proto.mean_sim, 0.0, proto.support_samples))
        return result

    @property
    def background_library(self):
        result = []
        for lbl, proto in self.background_protos.items():
            if proto.is_initialized():
                result.append((lbl, proto.mean, proto.mean_sim, 0.0, proto.support_samples))
        return result

    @property
    def known_centers(self):
        """兼容属性：返回已知原型中心字典 {label: [center, ...]}。"""
        result = {}
        for lbl, proto in self.known_protos.items():
            if proto.is_initialized():
                result[lbl] = [proto.mean]
        return result

    def get_known_prototypes(self):
        labels, centers = [], []
        for lbl, proto in self.known_protos.items():
            if proto.is_initialized():
                labels.append(lbl)
                centers.append(proto.mean.detach().cpu())
        if not centers:
            return None, None
        return labels, torch.stack(centers)

    def get_unknown_prototypes(self):
        labels, centers = [], []
        for lbl, proto in self.unknown_protos.items():
            if proto.is_initialized():
                labels.append(lbl)
                centers.append(proto.mean.detach().cpu())
        if not centers:
            return None, None
        return labels, torch.stack(centers)

    def get_background_prototypes(self):
        labels, centers = [], []
        for lbl, proto in self.background_protos.items():
            if proto.is_initialized():
                labels.append(lbl)
                centers.append(proto.mean.detach().cpu())
        if not centers:
            return None, None
        return labels, torch.stack(centers)

    def dedup_unknown_vs_known(self, threshold=0.9):
        """对每个未知原型，若与任一已知原型 cos>threshold, 从未知库删除该条。

        触发即认为二者是同一物体(已知标签已定), 未知原型冗余, 仅保留已知。
        返回被删除的未知标签数。
        """
        if not self.unknown_protos or not self.known_protos:
            return 0
        _k_labels, k_protos = self.get_known_prototypes()
        if k_protos is None or len(k_protos) == 0:
            return 0
        k_protos = F.normalize(k_protos, dim=1)
        removed = 0
        for lbl, proto in list(self.unknown_protos.items()):
            if not proto.is_initialized():
                continue
            center = F.normalize(proto.mean.detach().cpu().unsqueeze(0), dim=1)
            if float((center @ k_protos.T).max().item()) > threshold:
                del self.unknown_protos[lbl]
                removed += 1
        return removed

    def dedup_unknown_vs_background(self, threshold=0.85):
        """对每个未知原型，若与任一背景原型 cos>threshold, 从未知库删除。

        背景模式(天空/地面/墙)在大多数图中正确入库为背景原型；仅极少数图中的小块
        背景经引导期漏进 unknown_buffer 聚成"背景型虚拟未知簇"。此处以与背景库的
        高相似度识别并删除它们。与 UK 去重同结构, 应在 dedup_unknown_vs_known 之后跑。
        返回被删除的未知标签数。
        """
        if not self.unknown_protos or not self.background_protos:
            return 0
        _b_labels, b_protos = self.get_background_prototypes()
        if b_protos is None or len(b_protos) == 0:
            return 0
        b_protos = F.normalize(b_protos, dim=1)
        removed = 0
        for lbl, proto in list(self.unknown_protos.items()):
            if not proto.is_initialized():
                continue
            center = F.normalize(proto.mean.detach().cpu().unsqueeze(0), dim=1)
            if float((center @ b_protos.T).max().item()) > threshold:
                del self.unknown_protos[lbl]
                removed += 1
        return removed

    def dedup_unknown_vs_unknown(self, threshold=0.90):
        """未知原型互去重：把互相 cos>threshold 的近重复原型按 count 加权合并。

        此前只有 UK/UB 两个跨通道去重，*没有* unknown-vs-unknown，且 UNKNOWN_MERGE_SIM
        被放宽到 0.99 + _create_protos_by_sacd 无上限，导致近重复(0.85-0.99)未知原型
        无限累积、再被 EM M-step 拖到精确 cos=1.0。此函数按"保留较小 ID 作幸存者"
        的规则合并(其余不重编号，_unknown_counter 单调递增不冲突)。
        返回被合并删除的未知原型数。
        """
        if not self.unknown_protos:
            return 0
        alive = {lbl: p for lbl, p in self.unknown_protos.items() if p.is_initialized()}
        if len(alive) < 2:
            return 0
        ids = sorted(alive)
        cen = {lbl: F.normalize(alive[lbl].mean.detach().cpu().unsqueeze(0), dim=1).squeeze(0)
               for lbl in ids}
        removed = 0
        for i in range(len(ids)):
            li = ids[i]
            if li not in alive:
                continue
            for j in range(i + 1, len(ids)):
                lj = ids[j]
                if lj not in alive:
                    continue
                if float((cen[li] @ cen[lj]).item()) < threshold:
                    continue
                pi, pj = alive[li], alive[lj]
                ci = max(1, int(pi.count)); cj = max(1, int(pj.count))
                mi = pi.mean.detach().cpu(); mj = pj.mean.detach().cpu()
                pi.mean = F.normalize(((mi * ci) + (mj * cj)).unsqueeze(0), p=2, dim=1).squeeze(0)
                pi.cov = ((pi.cov.detach().cpu() * ci) + (pj.cov.detach().cpu() * cj)) / (ci + cj)
                pi.count = ci + cj
                pi.mix_coef = 1.0 / len(alive)
                cen[li] = F.normalize(pi.mean.unsqueeze(0), p=2, dim=1).squeeze(0)
                del alive[lj]
                removed += 1
        self.unknown_protos = alive
        return removed

    def reset_unknown_accumulation(self, task_id=None):
        """任务切换时清空未知缓冲(防止跨任务噪声)，但保留已确认的未知原型。

        与任务开始对账(reconcile_unknown_at_task_start)配合: 对账删的是已确认且
        与新任务已知类重复的旧未知原型, 这里清的是尚未聚成原型的跨任务残留特征。

        额外: 若 task_id 命中 cfg.UNKNOWN_PROTO_RESET_AT_TASK_START（默认 [2]），
        则连已确认的 unknown_protos 一并清空并重置 _unknown_counter, 令该任务从
        零重建未知库; 未在列表内的任务(如 T3/T4)照常继承上一任务未知库。
        """
        self.unknown_buffer = []
        self.unknown_score_buffer = []
        self.unknown_conf_buffer = []
        self.unknown_candidate_buffer = []
        self.unknown_pending = []
        self._sacd_flush_count = 0
        self._strategy_logged = False
        _reset_tasks = getattr(self.cfg, 'UNKNOWN_PROTO_RESET_AT_TASK_START', None) or []
        if task_id is not None and int(task_id) in [int(t) for t in _reset_tasks]:
            self.unknown_protos = {}
            self._unknown_counter = 0
            print(f"[Unknown-Reset] clear confirmed unknown_protos at task {task_id} start", flush=True)

    def get_support_samples(self, device=None, channel: str = 'known'):
        if channel == 'known':
            protos = self.known_protos
        elif channel == 'unknown':
            protos = self.unknown_protos
        else:
            protos = self.background_protos
        all_samples = []
        for proto in protos.values():
            if proto.support_samples:
                all_samples.extend(proto.support_samples)
        if not all_samples:
            return None
        if device is not None:
            all_samples = [
                s.to(device) if torch.is_tensor(s) else torch.as_tensor(s, device=device)
                for s in all_samples
            ]
        return torch.stack(all_samples)

    def flush_known_buffers(self):
        for class_id in list(self.known_buffer.keys()):
            self.known_buffer[class_id] = []

    def add_unknown_by_kmeans(self, features, k_max=6, meta_scores=None):
        if features is None or len(features) == 0:
            return 0
        self.update_unknown_em(
            features,
            max_unknown_protos=k_max,
            new_proto_threshold=float(getattr(self.cfg, 'UNKNOWN_NEW_PROTO_THRESHOLD', 0.6)),
            meta_scores=meta_scores,
        )
        return len(self.unknown_protos)

    def add_background_by_kmeans(self, n_clusters=4, min_sim=0.5, min_samples=None):
        if len(self.background_buffer) == 0:
            return 0
        feats = torch.stack(self.background_buffer)
        self.background_buffer = []
        self.update_background_em(feats)
        return len(self.background_protos)

    def compute_health(self):
        """计算原型库健康状态：pairwise_mean、冲突对、分离对。"""
        labels, centers = self.get_known_prototypes()
        if centers is None or len(centers) < 2:
            return {'pairwise_mean': 0.0, 'n_conflict': 0, 'n_separated': 0, 'n_protos': 0}

        centers_norm = F.normalize(centers, p=2, dim=1)
        sim = centers_norm @ centers_norm.T
        K = sim.shape[0]

        pairwise_sims = []
        for i in range(K):
            for j in range(i+1, K):
                pairwise_sims.append(float(sim[i, j].item()))

        if not pairwise_sims:
            return {'pairwise_mean': 0.0, 'n_conflict': 0, 'n_separated': 0, 'n_protos': K}

        pairwise_mean = sum(pairwise_sims) / len(pairwise_sims)
        n_conflict = sum(1 for s in pairwise_sims if s > 0.8)
        n_separated = sum(1 for s in pairwise_sims if s < 0.5)

        return {
            'pairwise_mean': pairwise_mean,
            'n_conflict': n_conflict,
            'n_separated': n_separated,
            'n_protos': K,
        }

    def _select_support_samples(self, features: torch.Tensor, center: torch.Tensor):
        """支持样本 = 距簇心最远的 SUPPORT_TOP_K 个真实样本(边界支撑)。"""
        n = len(features)
        k = min(int(getattr(self.cfg, 'SUPPORT_TOP_K', 5)), n)
        if k <= 0:
            return list(range(min(3, n)))
        dist = torch.cdist(features, center.unsqueeze(0))[:, 0]
        return torch.topk(dist, k, largest=True).indices.tolist()

    def _serialize_proto(self, proto):
        """将 GMMPrototype 序列化为字典。"""
        if proto is None or not proto.is_initialized():
            return None
        return {
            'label': proto.label,
            'mean': proto.mean.detach().cpu(),
            'cov': proto.cov.detach().cpu(),
            'mix_coef': proto.mix_coef,
            'count': proto.count,
            'mean_sim': proto.mean_sim,
            'support': [s.detach().cpu() for s in proto.support_samples] if proto.support_samples else None,
        }

    def _deserialize_proto(self, data, label=None):
        """从字典反序列化为 GMMPrototype。label 可从外部传入（字典key）。"""
        if data is None:
            return None
        lbl = int(data['label']) if 'label' in data else (int(label) if label is not None else 0)
        proto = GMMPrototype(
            label=lbl,
            feature_dim=self.feature_dim,
            ema_alpha=self.ema_alpha,
        )
        proto.mean = data['mean'].clone()
        proto.cov = data['cov'].clone()
        proto.mix_coef = float(data.get('mix_coef', 1.0))
        proto.count = int(data.get('count', 0))
        proto.mean_sim = float(data.get('mean_sim', 0.0))
        supp = data.get('support', None)
        proto.support_samples = [s.clone() for s in supp] if supp is not None else []
        return proto

    def state_dict(self):
        """序列化原型库为字典。

        update_step_count 一起存：否则 ckpt 无法自证"原型到底被 EM 更新过没有"。
        已知原型的更新计数随状态一起持久化。
        """
        return {
            'known_protos': {str(lbl): self._serialize_proto(p) for lbl, p in self.known_protos.items()},
            'unknown_protos': {str(lbl): self._serialize_proto(p) for lbl, p in self.unknown_protos.items()},
            'background_protos': {str(lbl): self._serialize_proto(p) for lbl, p in self.background_protos.items()},
            '_unknown_counter': self._unknown_counter,
            '_bg_counter': self._bg_counter,
            'update_step_count': int(getattr(self, 'update_step_count', 0)),
        }

    def load_state_dict(self, sd, device=None):
        """从字典反序列化原型库。"""
        self.known_protos = {}
        self.unknown_protos = {}
        self.background_protos = {}

        for lbl_str, p_data in (sd.get('known_protos') or {}).items():
            proto = self._deserialize_proto(p_data, label=lbl_str)
            if proto is not None:
                proto.mean = proto.mean.detach().cpu()
                proto.cov = proto.cov.detach().cpu()
                self.known_protos[int(lbl_str)] = proto

        for lbl_str, p_data in (sd.get('unknown_protos') or {}).items():
            proto = self._deserialize_proto(p_data, label=lbl_str)
            if proto is not None:
                proto.mean = proto.mean.detach().cpu()
                proto.cov = proto.cov.detach().cpu()
                self.unknown_protos[int(lbl_str)] = proto

        for lbl_str, p_data in (sd.get('background_protos') or {}).items():
            proto = self._deserialize_proto(p_data, label=lbl_str)
            if proto is not None:
                proto.mean = proto.mean.detach().cpu()
                proto.cov = proto.cov.detach().cpu()
                self.background_protos[int(lbl_str)] = proto

        self._unknown_counter = int(sd.get('_unknown_counter', 0))
        self._bg_counter = int(sd.get('_bg_counter', 0))
        self.update_step_count = int(sd.get('update_step_count', 0))

        if self.known_protos and all(int(getattr(p, 'count', 0)) == 0
                                     for p in self.known_protos.values()):
            import logging
            logging.getLogger('MEMO').warning(
                "[Proto] 加载的已知原型 count 全为 0（update_step_count=%d）："
                "原型可能从未被 EM 更新，或来自由早期版本保存的 checkpoint", self.update_step_count)

    def get_class_support_samples(self, class_id: int, channel: str = 'known'):
        """按类标签返回该类的支持样本（用于MMD聚类保持损失）。
        
        Args:
            class_id: 类标签
            channel: 'known' / 'unknown' / 'background'
        
        Returns:
            [M, D] 支持样本张量，或None
        """
        if channel == 'known':
            protos = self.known_protos
        elif channel == 'unknown':
            protos = self.unknown_protos
        else:
            protos = self.background_protos
        
        if class_id not in protos:
            return None
        proto = protos[class_id]
        if not proto.support_samples:
            return None
        return torch.stack(proto.support_samples)
