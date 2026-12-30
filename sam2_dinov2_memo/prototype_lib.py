"""三通道原型库：已知/未知/背景，全部用同一套 K-means 原型学习法。

原型为 L2 归一化的 PROJECTION_DIM 维向量。三库元素结构一致:
    (label, center_vec, mean_sim, std_sim, support_samples)
center_vec = 距簇心最近的具体样本特征(论文定义); support_samples 供 MMD 簇保持损失使用。

通道学习法一致(照论文):
- 已知   : 逐类 K-means(K=1 或 PROTO_PER_CLASS_K), 原型=最近样本
- 未知   : MiniBatch K-means(自适应 K, silhouette 选 K), 原型=最近样本
- 背景   : MiniBatch K-means(BG_NUM_PROTO), 原型=最近样本
去重迁移: 未知原型与任一已知原型 cos>UK_DEDUP_SIM -> 删未知(二者是同一物体, 保留已知)。
support_samples = 距簇心最远 k 个真实样本(边界支撑)。
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score

logger = logging.getLogger('MEMO')


class PrototypeLibrary:
    def __init__(self, device, feature_dim=512,
                 min_nu_samples=None, min_known_samples=None,
                 unknown_proto_enable=True, unknown_min_cluster_sim=0.0,
                 use_nn_sample=True, proto_per_class_k=1, support_k=5):
        self.device = device if device is not None else torch.device('cpu')
        self.feature_dim = feature_dim
        self.min_nu_samples = min_nu_samples or 50
        self.min_known_samples = min_known_samples or 20
        self.unknown_proto_enable = unknown_proto_enable
        self.unknown_min_cluster_sim = float(unknown_min_cluster_sim or 0.0)
        self.use_nn_sample = bool(use_nn_sample)
        self.proto_per_class_k = int(proto_per_class_k or 1)
        self.known_centers: dict = {}
        self.support_k = int(support_k or 5)

        self.known_library: list = []
        self.unknown_library: list = []
        self.background_library: list = []
        self.known_buffer: defaultdict = defaultdict(list)
        self.unknown_buffer: list = []
        self.background_buffer: list = []
        self.support_samples: defaultdict = defaultdict(list)
        self._unknown_counter = 0
        self._bg_counter = 0

    @staticmethod
    def normalize(vec: torch.Tensor) -> torch.Tensor:
        return F.normalize(vec, p=2, dim=-1)

    def _check_dim(self, feat: torch.Tensor):
        if feat.dim() == 1:
            feat = feat.unsqueeze(0)
        return feat

    def _grouped_sim(self, features, groups):
        """groups: list[(label, centers_list)] -> [N, len(groups)]，每类取该类多中心的最大相似度。"""
        n = features.size(0)
        rows, gid = [], []
        for gi, (_lbl, cl) in enumerate(groups):
            for c in cl:
                rows.append(c); gid.append(gi)
        if not rows:
            return torch.zeros(n, 0, device=features.device)
        Cm = torch.stack([r.to(features.device) for r in rows])
        sim = torch.mm(self.normalize(features), self.normalize(Cm).t())
        g = torch.as_tensor(gid, device=features.device)
        outs = []
        for gi in range(len(groups)):
            mask = g == gi
            if mask.any():
                outs.append(sim[:, mask].max(dim=1, keepdim=True)[0])
            else:
                outs.append(torch.full((n, 1), -1.0, device=features.device))
        return torch.cat(outs, dim=1)

    def get_library(self, channel: str):
        return {'known': self.known_library,
                'unknown': self.unknown_library,
                'background': self.background_library}.get(channel, self.known_library)

    def compute_similarity(self, features: torch.Tensor, library_type: str = 'known'):
        """features: [N,D] -> 与库中各"类"的余弦相似度 [N, C]。library_type: known/unknown/background。
        已知库支持每类多原型：相似度 = 该类 k 个中心的最大值(下 argmax 得类索引)。"""
        features = self._check_dim(features)
        if library_type == 'known' and self.known_library:
            groups = []
            for item in self.known_library:
                lbl = item[0]
                cents = self.known_centers.get(lbl) or [item[1]]
                groups.append((lbl, cents))
            return self._grouped_sim(features, groups)
        _l = self.get_library(library_type)
        if not _l:
            return torch.zeros(features.size(0), 0, device=features.device)
        return self._grouped_sim(features, [(item[0], [item[1]]) for item in _l])

    def get_known_prototypes(self):
        if not self.known_library:
            return None, None
        labels = [item[0] for item in self.known_library]
        centers = torch.stack([item[1].cpu() for item in self.known_library])
        return labels, centers

    def get_unknown_prototypes(self):
        if not self.unknown_library:
            return None, None
        labels = [item[0] for item in self.unknown_library]
        centers = torch.stack([item[1].cpu() for item in self.unknown_library])
        return labels, centers

    def get_background_prototypes(self):
        if not self.background_library:
            return None, None
        labels = [item[0] for item in self.background_library]
        centers = torch.stack([item[1].cpu() for item in self.background_library])
        return labels, centers

    def get_support_samples(self, device=None, channel: str = 'known'):
        """收集指定通道所有类的支持样本用于 MMD，返回 [M,D] 或 None。"""
        lib_labels = {item[0] for item in self.get_library(channel)}
        all_samples = []
        for lbl in lib_labels:
            samples = self.support_samples.get(lbl)
            if samples:
                all_samples.extend(samples)
        if not all_samples:
            return None
        gpu_labels = {lbl for lbl in lib_labels
                      for t in self.support_samples.get(lbl, []) if t.device.type != 'cpu'}
        if gpu_labels:
            logger.warning(f"[ProtoHealth] support_samples 违反 CPU-at-rest, "
                           f"GPU 存储标签({len(gpu_labels)}): {sorted(map(str, gpu_labels))[:10]}")
        dev = device or self.device
        return torch.stack([t.to(dev) for t in all_samples])

    def _select_support_samples(self, features: torch.Tensor, center: torch.Tensor):
        """支持样本 = 距簇心最远的 self.support_k 个真实样本(边界支撑)。

        使用最远 k 个边界样本覆盖簇的真实范围。样本不足则全取。
        """
        n = len(features)
        k = min(self.support_k, n)
        if k <= 0:
            return list(range(min(3, n)))
        dist = torch.cdist(features, center.unsqueeze(0))[:, 0]
        return torch.topk(dist, k, largest=True).indices.tolist()

    def _centers_from_kmeans(self, feats: torch.Tensor, labels: np.ndarray,
                             use_minibatch: bool = False):
        """对已聚类样本逐簇产出 (center, cluster_feats) 列表。

        center = 距簇均值最近的具体样本，与 use_nn_sample 无关。
        """
        feats_np = feats.detach().cpu().numpy()
        out = []
        for i in np.unique(labels):
            idx = np.where(labels == i)[0]
            if len(idx) < 3:
                continue
            cf = feats[idx]
            mean_f = F.normalize(cf.mean(dim=0), p=2, dim=0)
            sims = F.cosine_similarity(cf, mean_f.unsqueeze(0))
            center = F.normalize(cf[int(sims.argmax().item())], p=2, dim=0).detach()
            out.append((center, cf))
        return out

    def _add_cluster_entry(self, library: list, prefix: str,
                           counter_attr: str, center: torch.Tensor,
                           cluster_feats: torch.Tensor, library_label_set: set):
        """新增/加权合并一条原型到指定库(未知/背景共用)。返回 label。"""
        if center.device.type != 'cpu':
            logger.warning(f"[ProtoHealth] 在非 CPU 特征上构建原型(prefix={prefix}, "
                           f"center.device={center.device}) —— 违反 CPU-at-rest, 追查写入者")
        sims = F.cosine_similarity(cluster_feats, center.unsqueeze(0))
        mean_sim = float(sims.mean().item())
        std_sim = float(sims.std().item()) if len(sims) > 1 else 0.1
        if self.unknown_min_cluster_sim > 0 and mean_sim < self.unknown_min_cluster_sim:
            return None
        if library:
            existing = torch.stack([it[1].to(center.device) for it in library])
            sm, bi = F.cosine_similarity(center.unsqueeze(0), existing).max(dim=0)
            if float(sm) > 0.85:
                best_label = library[bi][0]
                old_center = library[bi][1].to(center.device)
                merged = self.normalize(0.7 * old_center + 0.3 * center).detach()
                support = self._select_support_samples(cluster_feats, merged)
                new_std = 0.5 * library[bi][3] + 0.5 * std_sim
                library[bi] = (best_label, merged, mean_sim, new_std,
                               [cluster_feats[j].detach().clone() for j in support])
                self.support_samples[best_label] = [
                    cluster_feats[j].detach().clone() for j in support]
                return best_label
        label = f'{prefix}{getattr(self, counter_attr)}'
        setattr(self, counter_attr, getattr(self, counter_attr) + 1)
        support_idx = self._select_support_samples(cluster_feats, center)
        support = [cluster_feats[j].detach().clone() for j in support_idx]
        library.append((label, center, mean_sim, std_sim, support))
        self.support_samples[label] = support
        return label

    def update_known_by_kmeans(self, class_id, features: torch.Tensor):
        """已知类累积特征做 K-means 更新。proto_per_class_k>1 时聚出 k 个中心(每类多原型)。"""
        features = self._check_dim(features)
        if len(features) < 2:
            return
        if len(features) >= 10:
            mean_f = F.normalize(features.mean(dim=0), p=2, dim=0)
            sims = F.cosine_similarity(features, mean_f.unsqueeze(0))
            keep = sims >= 0.3
            n_removed = int((~keep).sum().item())
            if n_removed > 0:
                logger.info(f"[Proto] 类{class_id} 离群剔除 {n_removed}/{len(features)} (cos<0.3)")
            features = features[keep]
            if len(features) < 2:
                return
        feats_np = features.detach().cpu().numpy()
        if not np.all(np.isfinite(feats_np)):
            return
        k = min(self.proto_per_class_k, max(1, len(features)))
        if k > 1:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(feats_np)
            counts = np.bincount(kmeans.labels_, minlength=k)
            cents = []
            main_count, primary_idx = -1, 0
            for i in range(k):
                c = torch.tensor(kmeans.cluster_centers_[i], device=features.device)
                c = self.normalize(c).detach()
                cents.append(c)
                if counts[i] > main_count:
                    main_count, primary_idx = int(counts[i]), i
            idx = np.where(kmeans.labels_ == primary_idx)[0]
            cf = features[idx]
            mean_f = F.normalize(cf.mean(dim=0), p=2, dim=0)
            sims = F.cosine_similarity(cf, mean_f.unsqueeze(0))
            primary_center = self.normalize(cf[int(sims.argmax().item())]).detach()
            self.known_centers[class_id] = cents
            for ci, c in enumerate(cents):
                cidx = np.where(kmeans.labels_ == ci)[0]
                cf_ = features[cidx]
                if len(cf_) == 0:
                    self.known_centers[class_id][ci] = c.detach()
                    continue
                mf = F.normalize(cf_.mean(dim=0), p=2, dim=0)
                self.known_centers[class_id][ci] = self.normalize(
                    cf_[int(F.cosine_similarity(cf_, mf.unsqueeze(0)).argmax().item())]).detach()
            new_center = primary_center
        else:
            kmeans = KMeans(n_clusters=1, random_state=42, n_init=10).fit(feats_np)
            new_center = self.normalize(
                torch.tensor(kmeans.cluster_centers_[0], device=features.device)).detach()
            sims = F.cosine_similarity(features, new_center.unsqueeze(0))
            new_center = self.normalize(features[int(sims.argmax().item())]).detach()
            self.known_centers[class_id] = [new_center]
        sims = F.cosine_similarity(features, new_center.unsqueeze(0))
        mean_sim = float(sims.mean().item())
        std_sim = float(sims.std().item()) if len(sims) > 1 else 0.1
        support_idx = self._select_support_samples(features, new_center)
        support_list = [features[i].detach().clone() for i in support_idx]
        for i, (lbl, *_rest) in enumerate(self.known_library):
            if lbl == class_id:
                self.known_library[i] = (class_id, new_center, mean_sim, std_sim, support_list)
                self.support_samples[class_id] = support_list
                return
        self.known_library.append((class_id, new_center, mean_sim, std_sim, support_list))
        self.support_samples[class_id] = support_list

    def flush_known_buffers(self):
        """对每个已知类缓冲做 K-means 更新并清空缓冲。"""
        for class_id, feats_list in list(self.known_buffer.items()):
            if len(feats_list) >= self.min_known_samples:
                feats = torch.stack(feats_list)
                self.update_known_by_kmeans(class_id, feats)
            self.known_buffer[class_id] = []

    def add_unknown_by_kmeans(self, features: torch.Tensor, k_max: int = 6):
        """未知通道缓冲 -> MiniBatch K-means 建未知原型。

        与论文 iUL 一致用 K-means 族; K 由 silhouette 在 [2, k_max] 自适应选(免人工设 K)。
        原型=最近样本; 与既有未知原型 cos>0.85 加权合并。
        """
        features = self._check_dim(features)
        if len(features) < max(3, self.min_nu_samples):
            return 0
        feats_np = features.detach().cpu().numpy()
        if not np.all(np.isfinite(feats_np)):
            return 0
        kmax = min(int(k_max), len(features) // 3)
        if kmax < 2:
            return 0
        best_k, best_labels, best_score = 1, None, -1.0
        for k in range(2, kmax + 1):
            if k >= len(features):
                break
            km = MiniBatchKMeans(n_clusters=k, random_state=42,
                                 batch_size=min(512, len(features)), n_init=5)
            lb = km.fit_predict(feats_np)
            if len(np.unique(lb)) < 2:
                continue
            sc = silhouette_score(feats_np, lb)
            if sc > best_score:
                best_score, best_k, best_labels = float(sc), k, lb
        if best_labels is None:
            return 0
        self._unknown_counter_names = None
        n_added = 0
        for center, cf in self._centers_from_kmeans(features, best_labels):
            lbl = self._add_cluster_entry(self.unknown_library, 'u', '_unknown_counter',
                                          center, cf, set())
            if lbl is not None:
                n_added += 1
        return n_added

    def add_background_by_kmeans(self, n_clusters=4, min_sim=0.5, min_samples=None):
        """背景缓冲 -> MiniBatch K-means 聚出多个背景原型(天空/地面/墙面等)。

        背景库上限为 n_clusters*2，达到上限后新簇替换最旧原型。
        合并逻辑复用 _add_cluster_entry(cos>0.85加权合并)。
        """
        min_samples = min_samples or max(self.min_known_samples * 3, n_clusters * 3)
        if len(self.background_buffer) < min_samples:
            return 0
        feats = torch.stack(self.background_buffer)
        self.background_buffer = []
        feats_np = feats.detach().cpu().numpy()
        if not np.all(np.isfinite(feats_np)):
            return 0
        n = min(n_clusters, max(1, len(feats) // 3))
        km = MiniBatchKMeans(n_clusters=n, random_state=42,
                             batch_size=min(512, len(feats)), n_init=5)
        labels = km.fit_predict(feats_np)
        max_lib_size = n_clusters * 2
        n_added = 0
        for center, cf in self._centers_from_kmeans(feats, labels):
            sims = F.cosine_similarity(cf, center.unsqueeze(0))
            mean_sim = float(sims.mean().item())
            if min_sim > 0 and mean_sim < min_sim:
                continue
            if len(self.background_library) >= max_lib_size and self.background_library:
                existing = torch.stack([it[1].to(center.device) for it in self.background_library])
                max_sim = float(F.cosine_similarity(center.unsqueeze(0), existing).max().item())
                if max_sim <= 0.85:
                    oldest_label = self.background_library[0][0]
                    self.support_samples.pop(oldest_label, None)
                    self.background_library.pop(0)
            lbl = self._add_cluster_entry(self.background_library, 'bg', '_bg_counter',
                                          center, cf, set())
            if lbl is not None:
                n_added += 1
        return n_added

    def dedup_unknown_vs_known(self, threshold=0.9):
        """对每个未知原型，若与任一已知原型 cos>threshold, 从未知库删除该条。

        触发即认为二者是同一物体(已知标签已定), 未知原型冗余, 仅保留已知。
        返回被删除的未知标签数。
        """
        if not self.unknown_library or not self.known_library:
            return 0
        k_labels, k_protos = self.get_known_prototypes()
        k_protos = F.normalize(k_protos, dim=1)
        unk = [it for it in self.unknown_library]
        removed = 0
        keep = []
        for (lbl, center, mean_sim, std_sim, supp) in unk:
            sims = F.cosine_similarity(F.normalize(center, dim=0).unsqueeze(0), k_protos)
            if float(sims.max().item()) > threshold:
                self.support_samples.pop(lbl, None)
                removed += 1
                continue
            keep.append((lbl, center, mean_sim, std_sim, supp))
        self.unknown_library = keep
        return removed

    def dedup_unknown_vs_background(self, threshold=0.85):
        """对每个未知原型，若与任一背景原型 cos>threshold, 从未知库删除。

        背景模式(天空/地面/墙)在大多数图中正确入库为背景原型；仅极少数图中的小块
        背景经引导期漏进 unknown_buffer 聚成"背景型虚拟未知簇"。此处以与背景库的
        高相似度识别并删除它们。与 UK 去重同结构, 应在 dedup_unknown_vs_known 之后跑。
        返回被删除的未知标签数。
        """
        if not self.unknown_library or not self.background_library:
            return 0
        _b_labels, b_protos = self.get_background_prototypes()
        b_protos = F.normalize(b_protos, dim=1)
        keep, removed = [], 0
        for (lbl, center, mean_sim, std_sim, supp) in self.unknown_library:
            sims = F.cosine_similarity(F.normalize(center, dim=0).unsqueeze(0), b_protos)
            if float(sims.max().item()) > threshold:
                self.support_samples.pop(lbl, None)
                removed += 1
                continue
            keep.append((lbl, center, mean_sim, std_sim, supp))
        self.unknown_library = keep
        return removed

    def reset_unknown_accumulation(self):
        """任务切换时清空未知缓冲(防止跨任务噪声)，但保留已确认的未知原型。"""
        self.unknown_buffer = []

    def state_dict(self):
        return {
            'known_library': self._serialize_lib(self.known_library, is_known=True),
            'unknown_library': self._serialize_lib(self.unknown_library, is_known=False),
            'background_library': self._serialize_lib(self.background_library, is_known=False),
            'known_centers': {str(k): [c.detach().cpu() for c in v]
                              for k, v in self.known_centers.items()},
            '_unknown_counter': self._unknown_counter,
            '_bg_counter': self._bg_counter,
        }

    def _serialize_lib(self, lib, is_known):
        out = []
        for item in lib:
            label, center, mean_sim, std_sim, supp = item
            supp = torch.stack(supp) if supp else None
            out.append({
                'label': label,
                'center': center.detach().cpu(),
                'mean_sim': mean_sim,
                'std_sim': std_sim,
                'support': supp.detach().cpu() if supp is not None else None,
            })
        return out

    def load_state_dict(self, sd, device=None):
        dev = 'cpu'
        self.known_library = self._load_lib(sd.get('known_library', []), dev)
        self.unknown_library = self._load_lib(sd.get('unknown_library', []), dev)
        self.background_library = self._load_lib(sd.get('background_library', []), dev)
        self.known_centers = {int(k): [t.to(dev) for t in v]
                              for k, v in (sd.get('known_centers') or {}).items()}
        self._unknown_counter = sd.get('_unknown_counter', 0)
        self._bg_counter = sd.get('_bg_counter', 0)
        for (lbl, *_ ) in self.known_library:
            self.support_samples[lbl] = self._support_for(sd.get('known_library', []), lbl)
        for (lbl, *_ ) in self.unknown_library:
            self.support_samples[lbl] = self._support_for(sd.get('unknown_library', []), lbl)
        for (lbl, *_ ) in self.background_library:
            self.support_samples[lbl] = self._support_for(sd.get('background_library', []), lbl)

    @staticmethod
    def _load_lib(entries, dev):
        out = []
        for e in entries:
            supp = [t.to(dev) for t in e['support']] if e.get('support') is not None else []
            out.append((e['label'], e['center'].to(dev),
                        e['mean_sim'], e['std_sim'], supp))
        return out

    @staticmethod
    def _support_for(entries, lbl):
        for e in entries:
            if e['label'] == lbl:
                return ([t.detach().cpu() for t in e['support']]
                        if e.get('support') is not None else [])
        return []
