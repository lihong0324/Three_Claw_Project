from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
except ImportError as e:
    raise ImportError(
        "This script requires scikit-learn. Install it with: pip install scikit-learn"
    ) from e


# ──────────────────────────────────────────────────────────────────────────────
# Contact-point selection (normalized mode)
# ──────────────────────────────────────────────────────────────────────────────
# Each contact map is first normalized so that its maximum equals
# `normalize_max` (default 1.0):
#     c_norm = contact / max(contact) * normalize_max
# Representative contact points are then those with
#     c_norm > normalized_threshold * normalize_max
# which is equivalent (in the raw contact scale) to
#     contact > normalized_threshold * max(contact)
# The selection is therefore invariant to the normalize_max scale.


def select_normalized_contact_points(
    contact_map: np.ndarray,
    normalized_threshold: float = 0.5,
    normalize_max: float = 1.0,
    eps: float = 1e-8,
    verbose: bool = False,
) -> Tuple[np.ndarray, float]:
    """Select representative contact points via per-map max normalization.

    Returns (mask: np.ndarray[bool], applied_threshold: float) where
    applied_threshold is expressed in the RAW contact scale
    (= normalized_threshold * max(contact)).

    Degenerate all-zero maps return an empty mask with applied_threshold = 0.
    """
    c = np.asarray(contact_map, dtype=np.float32).reshape(-1)
    N = int(c.size)
    c_max = float(c.max()) if N > 0 else 0.0

    if N == 0 or c_max <= eps:
        if verbose:
            print(f"[select_normalized_contact_points] degenerate contact "
                  f"(max={c_max:.6f}); returning empty mask")
        return np.zeros((N,), dtype=np.bool_), 0.0

    c_norm = c / c_max * float(normalize_max)
    threshold_norm = float(normalized_threshold) * float(normalize_max)
    mask = c_norm > threshold_norm
    applied_threshold = float(normalized_threshold) * c_max

    if verbose:
        n_sel = int(mask.sum())
        print(f"[select_normalized_contact_points] N={N} max(contact)={c_max:.4f} "
              f"normalize_max={normalize_max:.3f} "
              f"threshold_norm={threshold_norm:.4f} "
              f"applied_threshold_raw={applied_threshold:.4f} "
              f"selected={n_sel} ratio={n_sel / max(N, 1):.4f}")

    return mask.astype(np.bool_), applied_threshold


def normalize_np(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, eps, None)


def compute_principal_direction(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 2:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    centered = points - points.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(points.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)].astype(np.float32)

    norm = np.linalg.norm(principal)
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return principal / norm


def project_point_to_surface_np(point: np.ndarray, surface_points: np.ndarray) -> np.ndarray:
    point = np.asarray(point, dtype=np.float32).reshape(1, 3)
    surface_points = np.asarray(surface_points, dtype=np.float32)

    if surface_points.shape[0] == 0:
        return point.reshape(3).astype(np.float32)

    d2 = np.sum((surface_points - point) ** 2, axis=1)
    idx = int(np.argmin(d2))
    return surface_points[idx].astype(np.float32)


def sort_clusters_by_contact_strength(
    labels: np.ndarray,
    contact_values: np.ndarray,
    max_regions: Optional[int] = None,
) -> Tuple[np.ndarray, List[int]]:
    unique_ids = [cid for cid in np.unique(labels).tolist() if cid != -1]

    if len(unique_ids) == 0:
        return labels.copy(), []

    cluster_scores = []
    for cid in unique_ids:
        mask = labels == cid
        score = float(contact_values[mask].sum())
        cluster_scores.append((cid, score))

    cluster_scores.sort(key=lambda x: x[1], reverse=True)

    kept = [cid for cid, _ in cluster_scores]
    if max_regions is not None:
        kept = kept[:max_regions]

    remapped = np.full_like(labels, fill_value=-1)

    for new_id, old_id in enumerate(kept):
        remapped[labels == old_id] = new_id

    return remapped, kept


def build_cluster_features(
    obj_points: np.ndarray,
    obj_normals: Optional[np.ndarray],
    use_normals_in_clustering: bool,
    normal_weight: float,
) -> np.ndarray:
    xyz = obj_points.astype(np.float32)

    if not use_normals_in_clustering or obj_normals is None:
        return xyz

    normals = normalize_np(obj_normals.astype(np.float32))
    # normal_weight scales the normal contribution in the clustering feature
    # space. For thin-shell objects (cups, bowls, glasses), increase to 0.1–0.3
    # so interior and exterior wall points form separate clusters.
    feat = np.concatenate([xyz, normals * float(normal_weight)], axis=1)
    return feat.astype(np.float32)


def compute_geodesic_distance_matrix(
    obj_points: np.ndarray,
    obj_normals: Optional[np.ndarray],
    contact_indices: np.ndarray,
    knn_k: int = 10,
    occlusion_cos: float = 0.3,
    use_occlusion_filter: bool = True,
) -> Optional[np.ndarray]:
    """Approximate on-surface (geodesic) distances between contact points.

    Pipeline:
      1. Build a k-NN graph over the FULL object point cloud (edge weight =
         Euclidean length). Using all points keeps the graph connected even
         when the contact points themselves are sparse.
      2. Occlusion filter (needs normals): drop edges whose straight segment
         dives through the object interior. Edge (i, j) with unit direction
         u = (p_j - p_i)/|..| is blocked when
             dot(n_i, u) < -occlusion_cos  AND  dot(n_j, -u) < -occlusion_cos
         i.e. the segment leaves both endpoints through their back side —
         exactly the thin-wall inner/outer situation. Same-surface neighbors
         have near-tangential segments (dots ~ 0) and are kept.
      3. Multi-source Dijkstra from the contact points; return the
         [M, M] contact-to-contact geodesic distance matrix.

    Unreachable pairs (disconnected graph components) get 2x the largest
    finite distance so they naturally separate into different clusters.
    Returns None when the graph is degenerate (scipy missing / no edges).
    """
    try:
        from scipy.spatial import cKDTree
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
    except ImportError:
        print("[WARN] scipy unavailable; geodesic clustering falls back to euclidean.")
        return None

    obj_points = np.asarray(obj_points, dtype=np.float32)
    N = obj_points.shape[0]
    k = int(min(knn_k + 1, N))  # +1: query includes the point itself
    if N < 2 or k < 2:
        return None

    tree = cKDTree(obj_points)
    nn_dists, nn_idxs = tree.query(obj_points, k=k)
    src = np.repeat(np.arange(N), k - 1)
    dst = nn_idxs[:, 1:].reshape(-1)
    w = nn_dists[:, 1:].reshape(-1).astype(np.float32)

    keep = w > 1e-12
    if use_occlusion_filter and obj_normals is not None:
        normals = normalize_np(np.asarray(obj_normals, dtype=np.float32))
        u = obj_points[dst] - obj_points[src]
        u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
        blocked = (
            ((normals[src] * u).sum(axis=1) < -float(occlusion_cos))
            & ((normals[dst] * -u).sum(axis=1) < -float(occlusion_cos))
        )
        keep = keep & ~blocked

    src, dst, w = src[keep], dst[keep], w[keep]
    if src.size == 0:
        return None

    graph = csr_matrix((w, (src, dst)), shape=(N, N))
    graph = graph.maximum(graph.T)  # symmetrize (occlusion test is symmetric)

    contact_indices = np.asarray(contact_indices, dtype=np.int64)
    dist_from_contact = dijkstra(csgraph=graph, directed=False, indices=contact_indices)
    D = dist_from_contact[:, contact_indices].astype(np.float32)

    finite = D[np.isfinite(D)]
    if finite.size == 0:
        return None
    D[~np.isfinite(D)] = float(finite.max()) * 2.0
    np.fill_diagonal(D, 0.0)
    return D


def enforce_region_connectivity(
    labels: np.ndarray,
    contact_points: np.ndarray,
    contact_normals: Optional[np.ndarray] = None,
    nn_k: int = 6,
    dist_factor: float = 2.5,
    occlusion_cos: float = 0.3,
    use_occlusion_filter: bool = True,
) -> np.ndarray:
    """Split every cluster into spatially connected components.

    Agglomerative clustering optimizes distance contrast, not contiguity, so a
    cluster can consist of several patches with visible gaps between them
    (e.g. separate finger contacts merged into one 'region'). This post-step
    makes contiguity a hard guarantee:

      1. Build a k-NN graph over the contact points; keep an edge only if its
         length <= dist_factor * (median 1st-NN distance) — larger gaps count
         as 'disconnected' — and (optionally) it passes the same occlusion
         test used for geodesic distances, so thin-wall inner/outer points
         never bridge a component.
      2. Within each cluster, every connected component becomes its own
         region label.

    Components smaller than min_region_size are cleaned up by the existing
    filter downstream. Returns new labels (0..m-1). Never merges clusters.
    """
    try:
        from scipy.spatial import cKDTree
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        print("[WARN] scipy unavailable; skipping connectivity enforcement.")
        return labels

    n = contact_points.shape[0]
    if n < 2:
        return labels

    k = int(min(nn_k + 1, n))
    tree = cKDTree(contact_points)
    nn_dists, nn_idxs = tree.query(contact_points, k=k)
    if k < 2:
        return labels
    max_edge = float(dist_factor) * float(np.median(nn_dists[:, 1]))

    src = np.repeat(np.arange(n), k - 1)
    dst = nn_idxs[:, 1:].reshape(-1)
    w = nn_dists[:, 1:].reshape(-1)
    keep = (w > 1e-12) & (w <= max_edge)

    if use_occlusion_filter and contact_normals is not None:
        normals = normalize_np(np.asarray(contact_normals, dtype=np.float32))
        u = contact_points[dst] - contact_points[src]
        u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
        blocked = (
            ((normals[src] * u).sum(axis=1) < -float(occlusion_cos))
            & ((normals[dst] * -u).sum(axis=1) < -float(occlusion_cos))
        )
        keep = keep & ~blocked

    graph = csr_matrix((np.ones(int(keep.sum())), (src[keep], dst[keep])), shape=(n, n))
    graph = graph.maximum(graph.T)

    new_labels = np.full_like(labels, -1)
    next_id = 0
    for c in np.unique(labels):
        if c < 0:
            continue
        idx = np.where(labels == c)[0]
        n_comp, comp = connected_components(graph[np.ix_(idx, idx)], directed=False)
        for ci in range(n_comp):
            new_labels[idx[comp == ci]] = next_id
            next_id += 1
    return new_labels


def _cluster_medoids(distance_matrix: np.ndarray, labels: np.ndarray) -> Dict[int, int]:
    """Index of each cluster's medoid (min summed intra-cluster distance)."""
    medoids = {}
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        sub = distance_matrix[np.ix_(idx, idx)]
        medoids[int(c)] = int(idx[sub.sum(axis=1).argmin()])
    return medoids


def cluster_agglomerative_auto_k(
    features: np.ndarray,
    contact_points: np.ndarray,
    max_k: int = 5,
    min_silhouette: float = 0.45,
    min_center_dist: float = 0.015,
    linkage: str = "average",
    distance_matrix: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Agglomerative clustering with silhouette-based automatic k selection.

    A density-free clustering for sparse-but-structured contact points:
      * does not depend on a density/eps threshold (no chaining, no shattering)
      * uses average/complete linkage which avoids single-linkage chaining
      * sweeps k=2..max_k and keeps the k with the best silhouette

    When `distance_matrix` is given (geodesic mode) it is used as a
    precomputed metric for both clustering and silhouette, and Gate 2 checks
    the GEODESIC distance between cluster medoids instead of the Euclidean
    distance between cluster mean centers — so thin-wall inner/outer splits
    (tiny XYZ separation, large on-surface separation) are allowed.

    Conservatism is built in: a multi-cluster split is accepted ONLY if the
    best silhouette >= min_silhouette AND the clusters are separated by
    >= min_center_dist. Otherwise everything stays a single region
    (all-zeros) → support-only downstream. Returns labels over the contact
    points (0..k-1).
    """
    n = features.shape[0]
    labels_single = np.zeros((n,), dtype=np.int64)
    if n < 4:
        return labels_single

    precomputed = distance_matrix is not None
    if precomputed and linkage == "ward":
        # ward linkage cannot consume a precomputed metric
        linkage = "average"

    k_max = int(min(max_k, n - 1))
    best_k, best_sil, best_labels = 1, -1.0, labels_single

    for k in range(2, k_max + 1):
        try:
            if precomputed:
                labels = AgglomerativeClustering(
                    n_clusters=k, linkage=linkage, metric="precomputed"
                ).fit_predict(distance_matrix)
            else:
                labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(features)
        except Exception:
            continue
        if len(np.unique(labels)) < 2:
            continue
        try:
            if precomputed:
                sil = silhouette_score(distance_matrix, labels, metric="precomputed")
            else:
                sil = silhouette_score(features, labels)
        except Exception:
            continue
        if sil > best_sil:
            best_sil, best_k, best_labels = sil, k, labels.astype(np.int64)

    # Gate 1: structural quality.
    if best_k < 2 or best_sil < float(min_silhouette):
        return labels_single

    # Gate 2: cluster separation.
    if precomputed:
        # Geodesic separation between cluster medoids. Thin-wall inner/outer
        # clusters are only millimeters apart in XYZ but far apart on-surface,
        # so they pass here while genuinely adjacent patches still get merged.
        medoids = _cluster_medoids(distance_matrix, best_labels)
        ids = list(medoids.values())
        max_sep = 0.0
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                max_sep = max(max_sep, float(distance_matrix[ids[i], ids[j]]))
    else:
        uniq = np.unique(best_labels)
        centers = np.asarray([contact_points[best_labels == c].mean(axis=0) for c in uniq], dtype=np.float32)
        max_sep = 0.0
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                max_sep = max(max_sep, float(np.linalg.norm(centers[i] - centers[j])))
    if max_sep < float(min_center_dist):
        return labels_single

    return best_labels.astype(np.int64)


def build_regions_from_contact(
    obj_points: np.ndarray,
    contact_map: np.ndarray,
    obj_normals: Optional[np.ndarray] = None,
    normalized_threshold: float = 0.5,
    normalize_max: float = 1.0,
    max_regions: Optional[int] = 5,
    use_normals_in_clustering: bool = True,
    normal_weight: float = 0.0,  # disabled: caused region interleaving on elongated/shell contacts
    min_region_size: int = 8,
    silhouette_min: float = 0.30,
    silhouette_min_center_dist: float = 0.015,
    agglomerative_linkage: str = "average",
    cluster_metric: str = "geodesic",  # "euclidean" | "geodesic"
    knn_k: int = 10,
    occlusion_cos: float = 0.3,
    use_occlusion_filter: bool = True,
    enforce_connectivity: bool = True,
    connectivity_dist_factor: float = 2.5,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """Build contact regions.

    Pipeline:
      1. Normalize each contact map so its max equals `normalize_max`, then
         select representative contact points with
         c_norm > normalized_threshold * normalize_max.
      2. Cluster the selected points with agglomerative clustering +
         silhouette-based automatic k selection (conservative, density-free).
         cluster_metric:
           "euclidean" — XYZ feature space (default, original behavior)
           "geodesic"  — k-NN graph over the full cloud + occlusion filter +
                         Dijkstra on-surface distances (separates thin-wall
                         inner/outer contacts); falls back to euclidean when
                         the graph is degenerate.
      3. Connectivity enforcement (enforce_connectivity=True): each cluster is
         split into its spatially connected components, so a region can never
         contain internal gaps larger than
         connectivity_dist_factor * median NN distance.
      4. Sort regions by contact strength, drop tiny regions, compute stats.
    """

    obj_points = np.asarray(obj_points, dtype=np.float32)
    contact_map = np.asarray(contact_map, dtype=np.float32).reshape(-1)
    obj_normals = None if obj_normals is None else np.asarray(obj_normals, dtype=np.float32)

    N = obj_points.shape[0]

    assert contact_map.shape[0] == N, "contact_map length must match number of object points"
    if obj_normals is not None:
        assert obj_normals.shape[0] == N, "obj_normals length must match number of object points"

    if max_regions is not None:
        max_regions = int(max_regions)

    high_contact_mask, applied_threshold = select_normalized_contact_points(
        contact_map=contact_map,
        normalized_threshold=normalized_threshold,
        normalize_max=normalize_max,
        verbose=verbose,
    )

    region_ids = np.full((N,), fill_value=-1, dtype=np.int64)

    obj_center = obj_points.mean(axis=0).astype(np.float32)
    K = max_regions if max_regions is not None else 0

    def empty_result():
        return {
            "region_ids_per_point": region_ids,
            "contact_mask": high_contact_mask.astype(np.bool_),
            "region_valid_mask": np.zeros((K,), dtype=np.bool_) if max_regions is not None else np.zeros((0,), dtype=np.bool_),
            "region_point_masks": np.zeros((K, N), dtype=np.bool_) if max_regions is not None else np.zeros((0, N), dtype=np.bool_),
            "region_centers": np.zeros((K, 3), dtype=np.float32) if max_regions is not None else np.zeros((0, 3), dtype=np.float32),
            "region_sizes": np.zeros((K,), dtype=np.int64) if max_regions is not None else np.zeros((0,), dtype=np.int64),
            "region_contact_sums": np.zeros((K,), dtype=np.float32) if max_regions is not None else np.zeros((0,), dtype=np.float32),
            "region_contact_means": np.zeros((K,), dtype=np.float32) if max_regions is not None else np.zeros((0,), dtype=np.float32),
            "region_mean_normals": np.zeros((K, 3), dtype=np.float32) if max_regions is not None else np.zeros((0, 3), dtype=np.float32),
            "region_bbox_sizes": np.zeros((K, 3), dtype=np.float32) if max_regions is not None else np.zeros((0, 3), dtype=np.float32),
            "region_principal_dirs": np.zeros((K, 3), dtype=np.float32) if max_regions is not None else np.zeros((0, 3), dtype=np.float32),
            "region_dist_to_obj_center": np.zeros((K,), dtype=np.float32) if max_regions is not None else np.zeros((0,), dtype=np.float32),
            "num_regions": np.int64(0),
            "applied_threshold": np.float32(applied_threshold),
        }

    if not np.any(high_contact_mask):
        return empty_result()

    contact_points = obj_points[high_contact_mask]
    contact_values = contact_map[high_contact_mask]
    contact_normals = obj_normals[high_contact_mask] if obj_normals is not None else None

    if contact_points.shape[0] < 2:
        return empty_result()

    cluster_features = build_cluster_features(
        obj_points=contact_points,
        obj_normals=contact_normals,
        use_normals_in_clustering=use_normals_in_clustering,
        normal_weight=normal_weight,
    )

    geodesic_D = None
    if cluster_metric == "geodesic":
        geodesic_D = compute_geodesic_distance_matrix(
            obj_points=obj_points,
            obj_normals=obj_normals,
            contact_indices=np.where(high_contact_mask)[0],
            knn_k=int(knn_k),
            occlusion_cos=float(occlusion_cos),
            use_occlusion_filter=bool(use_occlusion_filter),
        )
        if geodesic_D is None and verbose:
            print("[build_regions_from_contact] geodesic graph degenerate; "
                  "using euclidean features instead")
    elif cluster_metric != "euclidean":
        raise ValueError(f"Unknown cluster_metric: {cluster_metric}. "
                         f"Expected 'euclidean' or 'geodesic'.")

    raw_labels = cluster_agglomerative_auto_k(
        features=cluster_features,
        contact_points=contact_points,
        max_k=int(max_regions) if max_regions is not None else 5,
        min_silhouette=float(silhouette_min),
        min_center_dist=float(silhouette_min_center_dist),
        linkage=str(agglomerative_linkage),
        distance_matrix=geodesic_D,
    )

    if enforce_connectivity:
        raw_labels = enforce_region_connectivity(
            labels=raw_labels,
            contact_points=contact_points,
            contact_normals=contact_normals,
            dist_factor=float(connectivity_dist_factor),
            occlusion_cos=float(occlusion_cos),
            use_occlusion_filter=bool(use_occlusion_filter),
        )

    sorted_labels, _ = sort_clusters_by_contact_strength(
        raw_labels,
        contact_values,
        max_regions=max_regions,
    )

    region_ids[high_contact_mask] = sorted_labels

    # Remove too-small regions, but never allow valid contact cases to collapse to 0 later.
    unique_new_ids = [rid for rid in np.unique(region_ids).tolist() if rid != -1]
    for rid in unique_new_ids:
        if np.sum(region_ids == rid) < int(min_region_size):
            region_ids[region_ids == rid] = -1

    kept_ids_after_filter = [rid for rid in np.unique(region_ids).tolist() if rid != -1]

    # All regions removed although contact exists.
    # Conservative: keep the entire high-contact set as a single region.
    if len(kept_ids_after_filter) == 0:
        region_ids = np.full((N,), fill_value=-1, dtype=np.int64)
        region_ids[high_contact_mask] = 0

    # Keep at most max_regions.
    if max_regions is not None:
        labels_contact = region_ids[high_contact_mask]
        labels_contact, _ = sort_clusters_by_contact_strength(
            labels_contact,
            contact_values,
            max_regions=max_regions,
        )
        region_ids = np.full((N,), fill_value=-1, dtype=np.int64)
        region_ids[high_contact_mask] = labels_contact

    # Compact region ids.
    kept_ids = [rid for rid in np.unique(region_ids).tolist() if rid != -1]
    remap = {old: new for new, old in enumerate(sorted(kept_ids))}

    for old, new in remap.items():
        region_ids[region_ids == old] = new

    num_regions = len(remap)

    K = max_regions if max_regions is not None else num_regions

    region_valid_mask = np.zeros((K,), dtype=np.bool_)
    region_point_masks = np.zeros((K, N), dtype=np.bool_)
    region_centers = np.zeros((K, 3), dtype=np.float32)
    region_sizes = np.zeros((K,), dtype=np.int64)
    region_contact_sums = np.zeros((K,), dtype=np.float32)
    region_contact_means = np.zeros((K,), dtype=np.float32)
    region_mean_normals = np.zeros((K, 3), dtype=np.float32)
    region_bbox_sizes = np.zeros((K, 3), dtype=np.float32)
    region_principal_dirs = np.zeros((K, 3), dtype=np.float32)
    region_dist_to_obj_center = np.zeros((K,), dtype=np.float32)

    for rid in range(num_regions):
        if rid >= K:
            break

        mask = region_ids == rid
        pts = obj_points[mask]
        vals = contact_map[mask]

        if pts.shape[0] == 0:
            continue

        region_valid_mask[rid] = True
        region_point_masks[rid, mask] = True

        raw_center = pts.mean(axis=0)
        region_centers[rid] = project_point_to_surface_np(raw_center, pts)
        region_sizes[rid] = int(mask.sum())
        region_contact_sums[rid] = float(vals.sum())
        region_contact_means[rid] = float(vals.mean()) if vals.size > 0 else 0.0

        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        region_bbox_sizes[rid] = (bbox_max - bbox_min).astype(np.float32)

        region_principal_dirs[rid] = compute_principal_direction(pts)

        center_offset = region_centers[rid] - obj_center
        region_dist_to_obj_center[rid] = float(np.linalg.norm(center_offset))

        if obj_normals is not None:
            mean_n = obj_normals[mask].mean(axis=0)
            mean_n = mean_n / max(np.linalg.norm(mean_n), 1e-8)
            region_mean_normals[rid] = mean_n.astype(np.float32)

    return {
        "region_ids_per_point": region_ids,
        "contact_mask": high_contact_mask.astype(np.bool_),
        "region_valid_mask": region_valid_mask,
        "region_point_masks": region_point_masks,
        "region_centers": region_centers,
        "region_sizes": region_sizes,
        "region_contact_sums": region_contact_sums,
        "region_contact_means": region_contact_means,
        "region_mean_normals": region_mean_normals,
        "region_bbox_sizes": region_bbox_sizes,
        "region_principal_dirs": region_principal_dirs,
        "region_dist_to_obj_center": region_dist_to_obj_center,
        "num_regions": np.int64(num_regions),
        "applied_threshold": np.float32(applied_threshold),
    }
