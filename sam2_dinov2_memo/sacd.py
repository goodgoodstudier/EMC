# -*- coding: utf-8 -*-
"""Self-Adaptive Category Discovery (SACD) for unknown clustering.

SACD selects the cluster count without a fixed K using a permutation-based
Gap statistic together with cross-seed ARI stability:

  1. Standardize features Z.
  2. For k = 1..K_max, compute the within-cluster dispersion W_obs(k) and a
     permuted-reference Gap(k); measure stability mean_ARI(k) over random
     KMeans initializations.
  3. Combine an elbow criterion, an ARI stability floor, and a Gap
     significance gate to select k*.
  4. Return KMeans(Z, k*) labels.

K_max is supplied by the caller (config.UNKNOWN_K_MAX). The module depends
only on NumPy and scikit-learn.
"""
import numpy as np

try:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    _SKLEARN_OK = True
except Exception:
    _SKLEARN_OK = False
    KMeans = None
    adjusted_rand_score = None

_ARI_FLOOR = 0.5


def _standardize(X: np.ndarray) -> np.ndarray:
    """列标准化（Z-score），零方差维度保持 0。"""
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, ddof=1, keepdims=True)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    return (X - mu) / sigma


def _l2norm(X: np.ndarray) -> np.ndarray:
    """行 L2 归一化（余弦空间）。"""
    X = np.asarray(X, dtype=np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _norm_space(X: np.ndarray, norm: str) -> np.ndarray:
    """按 SACD_NORM_SPACE 选择聚类/簇心/匹配所用的几何。"""
    return _l2norm(X) if norm == 'l2' else _standardize(X)


def force_kmeans_labels(X: np.ndarray, k: int, random_state: int = 42,
                        norm: str = 'l2') -> np.ndarray:
    """消融: 跳过 SACD 的 Gap/ARI 估计, 直接把缓冲聚成固定 k 簇, 返回 [N] 标签。"""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if _SKLEARN_OK and n >= 3 and k >= 1 and np.all(np.isfinite(X)):
        Z = _norm_space(X, norm)
        km = KMeans(n_clusters=int(k), init='k-means++', n_init=10, random_state=random_state)
        return km.fit_predict(Z).astype(int)
    return np.zeros(n, dtype=int)


def _within_dispersion(X: np.ndarray, k: int, seed: int) -> float:
    """W(k)：KMeans 的组内离差（inertia，即各点到簇心的平方距离和）。"""
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=seed)
    km.fit(X)
    return float(km.inertia_)


def _bootstrap_reference(X: np.ndarray, seed: int) -> np.ndarray:
    """生成 1 个 bootstrap 参考集：逐列随机置换（保留每列边际分布）。

    相比经典 Gap 的均匀分布参考（uniform[range]），逐列置换保留真实数据
    的边际分布，对高维稀疏/有界特征更稳健（distribution-aware）。
    """
    rng = np.random.default_rng(seed)
    R = np.empty_like(X)
    for j in range(X.shape[1]):
        R[:, j] = rng.permutation(X[:, j])
    return R


def _mean_ari_for_k(X: np.ndarray, k: int, n_runs: int, base_seed: int) -> float:
    """跨随机种子稳定性：R 次 KMeans 两两 ARI 的均值（k>=2）。"""
    labels_list = []
    for r in range(n_runs):
        km = KMeans(n_clusters=k, init='k-means++', n_init=10,
                    random_state=base_seed + r * 7919)
        labels_list.append(km.fit_predict(X))
    n = len(labels_list)
    if n < 2:
        return 0.0
    ari_sum = 0.0
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            ari_sum += float(adjusted_rand_score(labels_list[i], labels_list[j]))
            cnt += 1
    return ari_sum / max(cnt, 1)


def self_adaptive_category_discovery(
        X: np.ndarray,
        k_max: int = 12,
        n_bootstrap: int = 10,
        n_runs: int = 5,
        random_state: int = 42,
        min_k: int = 1,
        scan_max: int = 512,
        norm: str = 'l2'):
    """SACD：Gap statistic + 肘部法则 + ARI 稳定性共识，自适应决定簇数并聚类。

    Args:
        X: [N, D] 特征矩阵（float32/float64）。
        k_max: 候选簇上界 K_max（k 扫描范围 [min_k, k_max]）。
        n_bootstrap: Gap statistic 的 bootstrap 参考集数 B。
        n_runs: 每个 k 的 K-means 重复次数 R（跨种子稳定性）。
        random_state: 随机种子（保证可复现）。
        min_k: 扫描下界（默认 1）。
        scan_max: k 扫描最多使用的样本数；超过则先在该子集上选 K*，
            再用全量特征做一次 KMeans。避免 K_max=64 时 Gap/ARI 扫描过慢。

    Returns:
        (k_star, labels)：
            k_star: 共识选择的簇数（int，>=1）；
            labels: [N] 整型簇标签（k_star==1 时全 0）。
        无法聚类（样本不足/非有限值/sklearn 缺失）时返回 (1, zeros)。
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape

    if (not _SKLEARN_OK or n < 3 or not np.all(np.isfinite(X))):
        return 1, np.zeros(n, dtype=int)

    if scan_max and n > int(scan_max):
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n, size=int(scan_max), replace=False)
        k_star, _ = self_adaptive_category_discovery(
            X[idx], k_max=k_max, n_bootstrap=n_bootstrap, n_runs=n_runs,
            random_state=random_state, min_k=min_k, scan_max=0, norm=norm)
        if k_star < 2:
            return int(k_star), np.zeros(n, dtype=int)
        Z_full = _norm_space(X, norm)
        km_full = KMeans(n_clusters=int(k_star), init='k-means++', n_init=10,
                         random_state=random_state)
        labels_full = km_full.fit_predict(Z_full)
        return int(k_star), labels_full.astype(int)

    kmax = int(min(k_max, n // 2))
    if kmax < 1:
        return 1, np.zeros(n, dtype=int)

    Z = _norm_space(X, norm)
    base = int(random_state)

    gap_list = []
    s_map = {}
    ari_map = {}
    for k in range(min_k, kmax + 1):
        log_w_obs = np.log(_within_dispersion(Z, k, seed=base + k * 1000))
        log_w_refs = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            R = _bootstrap_reference(Z, seed=base + k * 1000 + b * 97)
            log_w_refs[b] = np.log(_within_dispersion(R, k, seed=base + k * 1000 + b * 97 + 13))
        gap = float(log_w_refs.mean() - log_w_obs)
        s_k = float(log_w_refs.std(ddof=1) / np.sqrt(max(n_bootstrap, 1)))
        gap_list.append((k, gap))
        s_map[k] = s_k
        if k >= 2:
            ari_map[k] = _mean_ari_for_k(Z, k, n_runs, base + k * 31)

    gap_dict = dict(gap_list)

    k_cls = 1
    for k in range(min_k, kmax):
        if gap_dict.get(k, -np.inf) >= gap_dict.get(k + 1, -np.inf) - s_map.get(k + 1, 0.0):
            k_cls = k
            break
    else:
        k_cls = kmax

    gap_base = gap_dict.get(min_k, 0.0)
    s_base = s_map.get(min_k, 0.0)
    valid = [k for k in range(2, kmax + 1)
             if ari_map.get(k, 0.0) >= _ARI_FLOOR
             and gap_dict[k] > gap_base + 2.0 * s_base]

    if not valid:
        return 1, np.zeros(n, dtype=int)
    max_ari = max(ari_map[k] for k in valid)
    best = [k for k in valid if ari_map[k] >= max_ari - 1e-9]
    k_star = min(best, key=lambda k: (abs(k - k_cls), -gap_dict[k]))

    if k_star == 1:
        return 1, np.zeros(n, dtype=int)
    km = KMeans(n_clusters=k_star, init='k-means++', n_init=10, random_state=base)
    labels = km.fit_predict(Z)
    return int(k_star), labels.astype(int)
