"""三通道原型学习损失（照抄论文 iSL-LRCP / iUL-LRCP 的四项损失）。

三个原型学习通道互不干扰、学习方法一致：
- 已知通道      : L_sc  (Eq.1 监督对比, 用 GT 标签)
- 未知通道      : L_pc  (Eq.5 伪对比, MiniBatch K-means 伪标签)
- 背景通道      : L_pc  (Eq.5 伪对比, 与未知通道同一实现)
三通道共享:
- L_push (Eq.3, 只对"上一任务旧原型"施力, task1 恒为 0 -> 论文语义)
- L_mmd  (Eq.2, 簇保持: 库中旧支持样本 vs 当前批新样本)

所有函数在输入不适用(空库/单样本)时返回零梯度张量, 避免 NaN / 除零。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans


class ISLLoss:
    def __init__(self, config):
        self.config = config
        self.tau_supcon = float(getattr(config, 'TAU_SUPCON', 0.07))
        self.tau_push = float(getattr(config, 'TAU_PUSH', 7.0))
        self.lambda_supcon_push = float(getattr(config, 'LAMBDA_SUPCON_PUSH', 1.0))
        self.mmd_sigma = float(getattr(config, 'MMD_SIGMA', 0.5))
        self.pc_kmax = int(getattr(config, 'PSEUDO_CONTRAST_MAX_K', 8))

    def _zero(self, ref):
        dev = ref.device if ref is not None else getattr(self.config, 'DEVICE', 'cpu')
        return torch.tensor(0.0, device=dev)

    def supervised_contrastive_loss(self, features, labels, class_weights=None):
        """Eq.(1): 对称监督对比损失(拉近同类 + 显式推远不同类)。

        Args:
            class_weights: [C] 各类权重(类平衡加权用), 样本少的类权重高; None=均匀加权。
        """
        features = F.normalize(features, dim=1)
        n = features.size(0)
        if n < 2:
            return self._zero(features)
        sim = features @ features.T / max(self.tau_supcon, 1e-3)
        exp_sim = torch.exp(sim).clamp(max=1e8)
        mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        mask.fill_diagonal_(0)
        pos = (exp_sim * mask).sum(dim=1)
        neg = exp_sim.sum(dim=1) - exp_sim.diag()
        denom = neg.clamp(min=1e-8)
        loss_pull = -torch.log((pos + 1e-8) / denom)
        neg_mask = 1.0 - mask
        neg_mask.fill_diagonal_(0)
        neg_exp_sum = (exp_sim * neg_mask).sum(dim=1).clamp(min=1e-8)
        loss_push = torch.log(1.0 + neg_exp_sum)
        loss_ = loss_pull + self.lambda_supcon_push * loss_push
        has_pos = (mask.sum(dim=1) > 0)
        if has_pos.any():
            if class_weights is not None:
                w = class_weights.to(labels.device)[labels[has_pos]].clamp(min=1e-6)
                w = w / w.sum() * len(w)
                return (loss_[has_pos] * w).mean()
            return loss_[has_pos].mean()
        return self._zero(features)

    def known_negative_contrastive_loss(self, known_feats, known_labels, neg_feats):
        """Eq.(1) 扩展: 已知类对比 + 背景(可含未知)特征作纯负样本。

        在已知类对比中把背景特征作为纯负样本纳入分母，将已知与背景特征拉开。

        known_feats [N,D]、known_labels [N] (int)、neg_feats [M,D] 均为 L2 归一化。
        """
        known_feats = F.normalize(known_feats, dim=1)
        neg_feats = F.normalize(neg_feats, dim=1)
        n = known_feats.size(0)
        m = neg_feats.size(0)
        if n < 2 or m < 1:
            return self._zero(known_feats)
        allf = torch.cat([known_feats, neg_feats], dim=0)
        sim = allf @ allf.T / max(self.tau_supcon, 1e-3)
        exp_sim = torch.exp(sim).clamp(max=1e8)
        pos_mask = (known_labels.unsqueeze(1) == known_labels.unsqueeze(0)).float()
        pos_mask.fill_diagonal_(0)
        pos = (exp_sim[:n, :n] * pos_mask).sum(dim=1)
        denom = exp_sim[:n, :].sum(dim=1) - exp_sim[:n, :n].diag()
        denom = denom.clamp(min=1e-8)
        loss_ = -torch.log((pos + 1e-8) / denom)
        has_pos = (pos_mask.sum(dim=1) > 0)
        if has_pos.any():
            return loss_[has_pos].mean()
        return self._zero(known_feats)

    def prototype_orthogonality_loss(self, feats, labels):
        """L_ortho = ||P@P.T - I||_F²，P 为各已知类当前批类均值（带梯度）。

        使用当前批带梯度的类均值组成 P，约束不同已知类的类均值彼此正交。
        feats [N,D] L2 归一化, labels [N] int。类均值两两正交, 对角=1 自动抵消。
        """
        feats = F.normalize(feats, dim=1)
        uniq = torch.unique(labels)
        ps = []
        for c in uniq:
            idx = labels == c
            if int(idx.sum()) >= 1:
                ps.append(feats[idx].mean(dim=0, keepdim=True))
        if len(ps) < 2:
            return self._zero(feats)
        P = F.normalize(torch.cat(ps, dim=0), dim=1)
        G = P @ P.T
        I = torch.eye(G.size(0), device=G.device)
        return ((G - I) ** 2).mean()

    def attention_entropy_loss(self, attn):
        """惩罚均匀注意力，使注意力集中于判别性 patch。

        attn: [N,L] (attn) 或 [H,N,L] (mh_attn, 头先平均)。均匀分布熵=1.0，最小化熵=聚焦。
        """
        if attn is None:
            return None
        a = attn
        if a.dim() == 3:
            a = a.mean(dim=0)
        a = a.clamp(min=1e-9)
        ent = -(a * a.log()).sum(-1) / np.log(a.size(-1))
        return ent.mean()

    def unknown_known_separation_loss(self, unknown_feats, known_protos, tau=0.85):
        """把未知特征对"任一已知原型"的最大余弦压到 tau 以下。

        仅对 unknown 特征施力，已知原型 detach。它不回退已知分类，只把
        未知样本从已知类邻域推出去；配合 pseudo_contrastive_loss 的簇内抱团，
        形成"簇内紧、离已知远"的未知表征。
        """
        if unknown_feats is None or known_protos is None:
            return self._zero(unknown_feats if unknown_feats is not None
                              else known_protos)
        u = F.normalize(unknown_feats, dim=1)
        k = F.normalize(known_protos.detach().to(u.device), dim=1)
        if u.size(0) < 1 or k.size(0) < 1:
            return self._zero(u)
        s_k = (u @ k.T).max(dim=1).values
        return torch.relu(s_k - float(tau)).mean()

    def unknown_prototype_contrastive_loss(self, unknown_feats, unknown_protos,
                                           known_protos=None, tau=0.10,
                                           min_sim=0.50):
        """未知原型伪类对比：把候选拉向最近的已发现未知原型，推离其他未知簇与已知类。

        使用库中已确认的未知原型作为伪类中心，对相似度达到 min_sim 的候选
        施加对比损失，提高未知类内紧致度。原型全部 detach，只训练特征。
        """
        if unknown_feats is None or unknown_protos is None:
            return self._zero(unknown_feats if unknown_feats is not None
                              else unknown_protos)
        u = F.normalize(unknown_feats, dim=1)
        p = F.normalize(unknown_protos.detach().to(u.device), dim=1)
        if u.size(0) < 1 or p.size(0) < 1:
            return self._zero(u)
        sim_u = u @ p.T
        pos_sim, pos_idx = sim_u.max(dim=1)
        valid = pos_sim >= float(min_sim)
        if not bool(valid.any()):
            return self._zero(u)
        logits = sim_u / max(float(tau), 1e-3)
        if known_protos is not None and len(known_protos) > 0:
            k = F.normalize(known_protos.detach().to(u.device), dim=1)
            logits = torch.cat([logits, u @ k.T / max(float(tau), 1e-3)], dim=1)
        return F.cross_entropy(logits[valid], pos_idx[valid])

    def pseudo_contrastive_loss(self, features):
        """Eq.(5): MiniBatch K-means 动态伪标签 -> 同一对比损失实现。

        与论文 iUL-LRCP 一致: 对新一批样本 latent 做 MiniBatch K-means 得到伪标签,
        再按 Eq.(1) 结构拉近同簇、推远异簇(样本带梯度, 聚类仅在 detach 特征上)。
        """
        features = F.normalize(features, dim=1)
        n = features.size(0)
        if n < 2:
            return self._zero(features)
        k = min(self.pc_kmax, n)
        if k < 2:
            return self._zero(features)
        x = features.detach().cpu().numpy()
        km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=min(256, n))
        pseudo = torch.from_numpy(km.fit_predict(x)).to(features.device).long()
        return self.supervised_contrastive_loss(features, pseudo)

    def push_away_loss(self, features, prototypes, stds):
        """Eq.(3): 当前批样本推离上一任务的旧原型, 按 1/(1-σ_j) 加权。

        prototypes: [C_prev, D] 上一任务该通道原型; stds: [C_prev] 对应类内标准差。
        task1(/首任务)时 prototypes 为空 -> 恒 0, 与论文一致, 不存在对跖漂移。
        """
        features = F.normalize(features, dim=1)
        if prototypes is None or len(prototypes) == 0:
            return self._zero(features)
        protos = F.normalize(prototypes.to(features.device), dim=1)
        sim = features @ protos.T
        stds = stds.to(features.device).clamp(min=0.01)
        weights = 1.0 / (1.0 - stds + 1e-6)
        return (sim * weights.unsqueeze(0)).sum(dim=1).mean() / max(self.tau_push, 1e-3)

    def mmd_loss(self, old_support, new_support, sigma=None):
        """Eq.(2): MMD 簇保持损失(RBF 内核), 保持该通道新旧表示的簇分布一致。"""
        if old_support is None or new_support is None:
            ref = old_support if old_support is not None else new_support
            return self._zero(ref)
        sigma = self.mmd_sigma if sigma is None else float(sigma)
        old_support = F.normalize(old_support, dim=1)
        new_support = F.normalize(new_support, dim=1)

        def rbf_kernel(X, Y):
            k_xx = torch.exp(-torch.cdist(X, X) ** 2 / (2 * sigma ** 2)).mean()
            k_yy = torch.exp(-torch.cdist(Y, Y) ** 2 / (2 * sigma ** 2)).mean()
            k_xy = torch.exp(-torch.cdist(X, Y) ** 2 / (2 * sigma ** 2)).mean()
            return k_xx + k_yy - 2 * k_xy

        return rbf_kernel(old_support, new_support)

    def query_prototype_contrastive_loss(self, features, labels, prototypes, proto_labels):
        """Query-Prototype对比吸引损失：将特征拉向自己类的原型，推离其他类的原型。

        解决的核心问题：原型排斥机制只推开了原型，但特征本身没有被拉向自己类的原型，
        导致推理时特征挤在一起，匹配不到正确的原型。

        与SupCon的区别：SupCon对比的是样本-样本，这里对比的是样本-原型。
        原型是detached的（无梯度），损失只调整特征（投影层参数）。

        Args:
            features: [N, D] 样本特征（带梯度）
            labels: [N] 样本的类标签
            prototypes: [K, D] 所有类原型（detached，无梯度）
            proto_labels: [K] 每个原型对应的类标签

        Returns:
            标量损失
        """
        if features is None or len(features) < 2 or prototypes is None or len(prototypes) < 2:
            return self._zero(features)

        features = F.normalize(features, dim=1)
        protos = F.normalize(prototypes.detach().to(features.device), dim=1)

        sim = features @ protos.T / max(self.tau_supcon, 1e-3)
        exp_sim = torch.exp(sim).clamp(max=1e8)

        loss = torch.tensor(0.0, device=features.device)
        n_valid = 0
        for i in range(len(features)):
            lbl = int(labels[i])
            pos_mask = (proto_labels == lbl)
            if pos_mask.sum() == 0:
                continue
            neg_mask = ~pos_mask
            if neg_mask.sum() == 0:
                continue

            pos_sim = exp_sim[i][pos_mask].sum()
            neg_sim = exp_sim[i][neg_mask].sum()
            denom = (pos_sim + neg_sim).clamp(min=1e-8)
            loss = loss - torch.log(pos_sim / denom)
            n_valid += 1

        if n_valid == 0:
            return self._zero(features)
        return loss / n_valid

    def pull_toward_loss(self, features, labels, prototypes, proto_labels):
        """拉向自己类原型损失：逐样本将特征拉向自己类的原型（1 - cosine similarity）。

        解决的核心问题：原型被排斥推开了，但特征本身没有被拉向自己类的原型，
        导致推理时特征与原型方向不一致，匹配错误。

        与query_prototype_contrastive_loss的区别：QP是对比损失（拉正推负），
        这里是简单的吸引损失（只拉正，不推负），更直接、更稳定。

        Args:
            features: [N, D] 样本特征（带梯度）
            labels: [N] 样本的类标签
            prototypes: [K, D] 所有类原型（detached，无梯度）
            proto_labels: [K] 每个原型对应的类标签

        Returns:
            标量损失
        """
        if features is None or len(features) == 0 or prototypes is None or len(prototypes) == 0:
            return self._zero(features)

        features = F.normalize(features, dim=1)
        protos = F.normalize(prototypes.detach().to(features.device), dim=1)

        loss = torch.tensor(0.0, device=features.device)
        n_valid = 0

        for i in range(len(features)):
            lbl = int(labels[i])
            pos_mask = (proto_labels == lbl)
            if pos_mask.sum() == 0:
                continue
            pos_sim = (features[i] @ protos[pos_mask].T).max()
            loss = loss + (1.0 - pos_sim)
            n_valid += 1

        if n_valid == 0:
            return self._zero(features)
        return loss / n_valid

    def prototype_feature_alignment_loss(self, features, labels, prototypes, proto_labels):
        """原型-特征均值对齐损失：按类计算特征均值，确保特征均值与原型方向一致。

        解决的核心问题：单个样本的特征可能有噪声，逐样本的pull_toward_loss可能不稳定。
        这里按类计算特征均值，用均值与原型的余弦距离作为损失，更稳定、更鲁棒。

        原理：每个类的特征均值应该与该类的原型方向一致。如果不一致，说明原型
        被排斥推到了错误的方向，需要通过损失调整特征（投影层参数），使特征均值
        重新对齐原型。

        Args:
            features: [N, D] 样本特征（带梯度）
            labels: [N] 样本的类标签
            prototypes: [K, D] 所有类原型（detached，无梯度）
            proto_labels: [K] 每个原型对应的类标签

        Returns:
            标量损失
        """
        if features is None or len(features) == 0 or prototypes is None or len(prototypes) == 0:
            return self._zero(features)

        features = F.normalize(features, dim=1)
        protos = F.normalize(prototypes.detach().to(features.device), dim=1)

        loss = torch.tensor(0.0, device=features.device)
        n_classes = 0

        unique_labels = labels.unique()
        for lbl in unique_labels:
            lbl = int(lbl)
            class_mask = (labels == lbl)
            if class_mask.sum() < 2:
                continue
            class_feats = features[class_mask]
            class_mean = F.normalize(class_feats.mean(dim=0, keepdim=True), dim=1)

            pos_mask = (proto_labels == lbl)
            if pos_mask.sum() == 0:
                continue
            pos_sim = (class_mean @ protos[pos_mask].T).max()
            loss = loss + (1.0 - pos_sim)
            n_classes += 1

        if n_classes == 0:
            return self._zero(features)
        return loss / n_classes


    def mmd_cluster_preserve_loss(self, features, labels, proto_lib):
        """MMD聚类保持损失：测量当前样本特征与原型支持样本的分布偏移。
        参考ISL-LRCP论文公式(2)，替代逐样本pull_toward，更稳定。"""
        if features is None or len(features) < 2:
            return self._zero(features)
        features = F.normalize(features, dim=1)
        unique_labels = labels.unique()
        total_mmd = torch.tensor(0.0, device=features.device)
        count = 0
        sigma = float(getattr(self.config, 'MMD_SIGMA', 1.0))
        for lbl in unique_labels:
            lbl_int = int(lbl.item())
            support = proto_lib.get_class_support_samples(lbl_int)
            if support is None or len(support) < 2:
                if lbl_int in proto_lib.known_protos and proto_lib.known_protos[lbl_int].is_initialized():
                    support = F.normalize(
                        proto_lib.known_protos[lbl_int].mean.unsqueeze(0).to(features.device), dim=1)
                else:
                    continue
            support = F.normalize(support.to(features.device), dim=1)
            class_mask = (labels == lbl)
            class_feats = features[class_mask]
            if len(class_feats) < 1:
                continue
            def rbf_kernel(X, Y, sigma):
                X_sq = (X ** 2).sum(dim=1, keepdim=True)
                Y_sq = (Y ** 2).sum(dim=1, keepdim=True)
                dist = X_sq + Y_sq.T - 2 * X @ Y.T
                return torch.exp(-dist.clamp(min=0) / (2 * sigma ** 2))
            k_xx = rbf_kernel(class_feats, class_feats, sigma).mean()
            k_yy = rbf_kernel(support, support, sigma).mean()
            k_xy = rbf_kernel(class_feats, support, sigma).mean()
            mmd = (k_xx + k_yy - 2 * k_xy).clamp(min=0)
            total_mmd = total_mmd + mmd
            count += 1
        if count == 0:
            return self._zero(features)
        return total_mmd / count

    def inverse_variance_push_away_loss(self, features, labels, proto_lib):
        """逆方差加权推远损失：新样本推离旧原型，松散聚类权重更高。
        参考ISL-LRCP论文公式(3)，用逆方差加权。"""
        if features is None or len(features) < 1:
            return self._zero(features)
        features = F.normalize(features, dim=1)
        tau_push = float(getattr(self.config, 'TAU_PUSH_AWAY', 7.0))
        total_loss = torch.tensor(0.0, device=features.device)
        count = 0
        for i in range(len(features)):
            lbl_int = int(labels[i].item())
            feat = features[i]
            for other_lbl, other_proto in proto_lib.known_protos.items():
                if other_lbl == lbl_int or not other_proto.is_initialized():
                    continue
                other_mean = F.normalize(other_proto.mean.to(features.device), dim=0)
                sim = (feat * other_mean).sum() / tau_push
                var = other_proto.cov.mean().clamp(max=0.99).item()
                inv_var_weight = 1.0 / (1.0 - var)
                total_loss = total_loss + inv_var_weight * sim
                count += 1
        if count == 0:
            return self._zero(features)
        return total_loss / count

    def conflict_push_loss(self, features, labels, proto_lib):
        """显式冲突对惩罚（config 方案1：LAMBDA_CONFLICT_PUSH）。

        直击主原型 cos>CONFLICT_COS_THRESH 的塌缩类对；用 hinge 而非 SupCon 的
        softmax（softmax 在饱和区梯度→0，hinge 梯度恒定），由两项组成：
          L_pos 锚定 : 特征须与自己类原型 cos>=CONFLICT_MARGIN_POS，否则推近（防真空漂移）
          L_neg 推远 : 对每个冲突类对(i,j)，把类 i 样本推离类 j 原型，hinge 超
                       CONFLICT_MARGIN_NEG 即推
        返回 anchor_lambda*L_pos + L_neg。
        """
        if features is None or len(features) < 1:
            return self._zero(features)
        dev = features.device
        thresh = float(getattr(self.config, 'CONFLICT_COS_THRESH', 0.85))
        neg_margin = float(getattr(self.config, 'CONFLICT_MARGIN_NEG', 0.3))
        pos_margin = float(getattr(self.config, 'CONFLICT_MARGIN_POS', 0.7))
        anchor_lambda = float(getattr(self.config, 'CONFLICT_ANCHOR_LAMBDA', 0.5))
        feat = F.normalize(features, dim=1)
        ent = []
        for lbl, proto in proto_lib.known_protos.items():
            if proto.is_initialized():
                ent.append((lbl, F.normalize(proto.mean.detach().to(dev), dim=0)))
        if len(ent) < 2:
            return self._zero(features)
        protos = torch.stack([e[1] for e in ent])
        plabels = [e[0] for e in ent]
        idx = {l: i for i, l in enumerate(plabels)}
        gram = protos @ protos.t()
        l_pos = torch.tensor(0.0, device=dev)
        l_neg = torch.tensor(0.0, device=dev)
        n_pos = n_neg = 0
        for s in range(feat.shape[0]):
            li = int(labels[s])
            if li not in idx:
                continue
            ri = idx[li]
            fi = feat[s]
            own = (fi * protos[ri]).sum()
            h_pos = pos_margin - own
            if h_pos > 0:
                l_pos = l_pos + h_pos
                n_pos += 1
            for mj in range(len(ent)):
                if mj == ri or gram[ri, mj] <= thresh:
                    continue
                sim = (fi * protos[mj]).sum()
                h_neg = sim - neg_margin
                if h_neg > 0:
                    l_neg = l_neg + h_neg
                    n_neg += 1
        if n_pos == 0 and n_neg == 0:
            return self._zero(features)
        l_pos = l_pos / max(n_pos, 1)
        l_neg = l_neg / max(n_neg, 1)
        return anchor_lambda * l_pos + l_neg
