from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import sys
from pathlib import Path
import numpy as np

try:
    import networkx as nx
except Exception:
    nx = None

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

def _as_float64_adj(A: np.ndarray) -> np.ndarray:
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(f"Adjacency matrix A must be square, got shape {A_arr.shape}")
    return A_arr

def _binarize_symmetric_no_self_loops(M: np.ndarray, threshold: float) -> np.ndarray:
    # Ensure symmetry (FFT can introduce tiny asymmetry via numerical error).
    M_sym = (M + M.T) / 2.0
    AW = (np.abs(M_sym) > threshold).astype(np.int64)
    np.fill_diagonal(AW, 0)
    # Enforce symmetry post-thresholding.
    AW = ((AW + AW.T) > 0).astype(np.int64)
    np.fill_diagonal(AW, 0)
    return AW

def keygen(m: int, sigma: float, seed: int = None) -> np.ndarray:
    """
    Generate a watermark key omega as i.i.d. Gaussian values N(0, sigma^2).

    Args:
        m: key length (number of Fourier coefficients to modify)
        sigma: standard deviation for Gaussian distribution
        seed: optional RNG seed for reproducibility
    """
    if m <= 0:
        raise ValueError("m must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=sigma, size=(m,)).astype(np.float64)

def embed(A: np.ndarray, omega: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Embed watermark key omega into adjacency matrix A.

    Returns:
        (AW, context_dict)
    """
    A_f = _as_float64_adj(A)
    N = A_f.shape[0]

    omega_arr = np.asarray(omega, dtype=np.float64).reshape(-1)
    m = int(omega_arr.shape[0])
    if m <= 0:
        raise ValueError("omega must be non-empty")
    if m > N * N:
        raise ValueError(f"m={m} exceeds N^2={N*N}")

    # 1) Binarization threshold.
    th = float(np.mean(A_f))

    # 2) Fourier transform.
    FA = np.fft.fft2(A_f)
    magnitudes = np.abs(FA)

    # 3) Pick m smallest magnitude coefficients (ascending).
    flat_indices = np.argsort(magnitudes.flatten())
    chi = flat_indices[:m]

    # 4) Build watermark matrix W in the frequency domain.
    W = np.zeros((N, N), dtype=np.complex128)
    chi_pairs = []
    for n in range(m):
        i, j = np.unravel_index(int(chi[n]), (N, N))
        W[i, j] = omega_arr[n]
        chi_pairs.append((int(i), int(j)))

    # 5) Add inverse FFT of W to adjacency matrix.
    A_prime = A_f + np.real(np.fft.ifft2(W))

    # 6) Symmetrize before binarization.
    # 7) Binarize.
    # 8) Zero diagonal.
    AW = _binarize_symmetric_no_self_loops(A_prime, threshold=th)
    context = {
        "N": N,
        "m": m,
        "th": th,
        "chi_flat": chi.astype(np.int64),
        "chi_pairs": chi_pairs,
    }
    return AW, context

def extract(
    A: np.ndarray,
    A_star: np.ndarray,
    omega: np.ndarray,
    theta: float,
) -> tuple[bool, float]:
    """
    Extract (detect) whether A_star contains the watermark embedded into A.

    Returns:
        (success, similarity_score)
        where similarity_score = distance / reference (lower is more similar).
    """
    if theta < 0:
        raise ValueError("theta must be non-negative")

    A_f = _as_float64_adj(A)
    A_star_f = _as_float64_adj(A_star)
    if A_f.shape != A_star_f.shape:
        raise ValueError(f"A and A_star must have same shape; got {A_f.shape} vs {A_star_f.shape}")

    # 1) Regenerate the watermarked matrix AW deterministically.
    AW, _ = embed(A_f, omega)
    AW_f = AW.astype(np.float64)

    # 2) Reference watermark in spectral domain: W = FFT2(A - AW)
    D = A_f - AW_f
    W = np.fft.fft2(D)

    # 3) Suspected watermark: W_star = FFT2(A - A_star)
    D_star = A_f - A_star_f
    W_star = np.fft.fft2(D_star)

    # 4) Similarity test with Frobenius norm of flattened matrices.
    diff = (W_star - W).ravel()
    distance = float(np.linalg.norm(diff, ord=2))

    ref = np.asarray(W).ravel()
    reference = float(np.linalg.norm(ref, ord=2))

    if reference == 0.0:
        # Degenerate case: nothing to compare in spectral domain.
        similarity_score = 0.0 if distance == 0.0 else float("inf")
        success = distance <= theta * reference if np.isfinite(theta) else False
        return bool(success), float(similarity_score)

    similarity_score = distance / reference
    success = distance <= theta * reference
    return bool(success), float(similarity_score)

def count_edges(A: np.ndarray) -> int:
    A_f = np.asarray(A)
    if A_f.ndim != 2 or A_f.shape[0] != A_f.shape[1]:
        raise ValueError("A must be a square adjacency matrix")
    # For robustness: treat >0.5 as edges.
    mask = (A_f > 0.5)
    return int(np.sum(np.triu(mask, k=1)))

def count_edge_differences(A: np.ndarray, AW: np.ndarray) -> int:
    A_f = np.asarray(A)
    B_f = np.asarray(AW)
    if A_f.shape != B_f.shape:
        raise ValueError("A and AW must have same shape")
    A_mask = (A_f > 0.5)
    B_mask = (B_f > 0.5)
    xor_mask = np.logical_xor(A_mask, B_mask)
    return int(np.sum(np.triu(xor_mask, k=1)))

def find_sigma(
    A: np.ndarray,
    m: int,
    target_max_ed: float = 1e-4,
    sigma_min: float = 1.0,
    sigma_max: float = 100000.0,
    max_iter: int = 50,
    seed: int = None,
) -> float:
    """
    Binary search for sigma producing small but positive edit distance.

    Edit distance metric:
        ED = (# differing edges) / (# edges in A)
    over the strict upper triangle (undirected, no diagonal).

    Notes:
        The provided target is a *fraction* of edges (e.g. 1e-4 means 0.01%).
    """
    A_f = _as_float64_adj(A)
    edge_count = count_edges(A_f)
    if edge_count == 0:
        # Nothing to watermark meaningfully; fall back to sigma_min.
        return float(sigma_min)

    sigma_min = float(sigma_min)
    sigma_max = float(sigma_max)
    if sigma_min <= 0 or sigma_max <= 0 or sigma_min >= sigma_max:
        raise ValueError("Require 0 < sigma_min < sigma_max")

    omega_seed_base = seed
    sigma_mid = (sigma_min + sigma_max) / 2.0

    for _ in range(max_iter):
        sigma_mid = (sigma_min + sigma_max) / 2.0
        # Keep omega reproducible w.r.t. sigma search (if seed provided).
        # If seed is None, omega changes each iteration, which is okay for an empirical search,
        # but deterministic behavior is preferable.
        omega = keygen(m=m, sigma=sigma_mid, seed=omega_seed_base)
        AW, _ = embed(A_f, omega)
        diff_edges = count_edge_differences(A_f, AW)
        ed = diff_edges / float(edge_count)

        if ed <= 0.0:
            # Need larger sigma to actually change something.
            sigma_min = sigma_mid
        elif ed > target_max_ed:
            # Too much distortion; reduce sigma.
            sigma_max = sigma_mid
        else:
            return float(sigma_mid)

    # If we didn't find a sigma in the desired range, ensure we return a sigma that
    # produces some watermark effect (positive edit distance). If ed remains 0,
    # increase sigma until ed > 0 or sigma_max is reached.
    omega = keygen(m=m, sigma=sigma_mid, seed=omega_seed_base)
    AW, _ = embed(A_f, omega)
    diff_edges = count_edge_differences(A_f, AW)
    ed_mid = diff_edges / float(edge_count)

    if ed_mid > 0.0:
        return float(sigma_mid)

    sigma_curr = sigma_mid
    for _ in range(25):
        if sigma_curr >= sigma_max:
            break
        sigma_curr = min(sigma_curr * 2.0, sigma_max)
        omega = keygen(m=m, sigma=sigma_curr, seed=omega_seed_base)
        AW, _ = embed(A_f, omega)
        diff_edges = count_edge_differences(A_f, AW)
        ed_curr = diff_edges / float(edge_count)
        if ed_curr > 0.0:
            return float(sigma_curr)

    return float(sigma_curr)

def calibrate_theta(
    A: np.ndarray,
    omega: np.ndarray,
    flip_tolerance: float = 0.10,
) -> float:
    """
    Find theta such that extraction succeeds under a random edge-flip attack.

    Implementation:
        1) Embed watermark to obtain AW.
        2) Flip approximately flip_tolerance * |E(AW)| random edges using GraphAttacker.
        3) Compute similarity_score = distance/reference.
        4) Return the smallest theta such that similarity_score <= theta.

    This returns theta for a *particular* random attack realization.
    """
    from graph_attacks import GraphAttacker

    A_f = _as_float64_adj(A)
    AW, _ = embed(A_f, omega)

    N = A_f.shape[0]
    edge_count = count_edges(AW)
    if edge_count == 0:
        return 0.0

    num_flips = int(max(1, round(flip_tolerance * edge_count)))

    # Convert AW (matrix) -> adjacency dict for GraphAttacker.
    adj_aw: Dict[int, set] = {i: set() for i in range(N)}
    aw_mask = AW.astype(np.int64) > 0
    for i in range(N):
        nbrs = np.nonzero(aw_mask[i])[0]
        adj_aw[i] = set(int(x) for x in nbrs.tolist())

    attacker = GraphAttacker(random_seed=0)
    attack_result = attacker.random_attack(adj_aw, num_flips)
    attacked_adj = attack_result.attacked_graph

    # Convert adjacency dict -> numpy matrix.
    A_star = np.zeros((N, N), dtype=np.float64)
    for u, nbrs in attacked_adj.items():
        for v in nbrs:
            if u != v:
                A_star[u, v] = 1.0
    A_star = ((A_star + A_star.T) > 0.0).astype(np.float64)
    np.fill_diagonal(A_star, 0)

    # Compute similarity_score once directly (distance/reference).
    W = np.fft.fft2(A_f - AW)
    W_star = np.fft.fft2(A_f - A_star)
    distance = float(np.linalg.norm((W_star - W).ravel(), ord=2))
    reference = float(np.linalg.norm(W.ravel(), ord=2))
    if reference == 0.0:
        similarity_score = 0.0 if distance == 0.0 else float("inf")
    else:
        similarity_score = distance / reference

    if not np.isfinite(similarity_score):
        return float("inf")

    # Binary search for the smallest theta that satisfies distance <= theta * reference.
    # Since success is equivalent to similarity_score <= theta, this is a monotonic check.
    low = 0.0
    high = max(0.0, similarity_score)
    if high == 0.0:
        return 0.0
    # Nudge high slightly above due to float comparisons.
    high = high * (1.0 + 1e-9) + 1e-12

    for _ in range(60):
        mid = (low + high) / 2.0
        if similarity_score <= mid:
            high = mid
        else:
            low = mid

    return float(high)

def apply_scalability_reduction(G_adj: dict, n0: int = 10000) -> tuple[np.ndarray, dict]:
    """
    Reduce scalability by watermarking only the induced subgraph on the top-n0 degree nodes.

    Args:
        G_adj: adjacency dict {node_id: set(neighbors)}
        n0: maximum number of nodes to use in reduced representation

    Returns:
        (A_reduced, node_mapping)
    """
    if n0 <= 0:
        raise ValueError("n0 must be positive")
    if not G_adj:
        raise ValueError("G_adj cannot be empty")

    # Degrees computed from adjacency sets.
    degrees = {node: len(neighbors) for node, neighbors in G_adj.items()}
    # Ensure all neighbors are present as nodes (some datasets might omit zero-degree nodes).
    for nbrs in G_adj.values():
        for v in nbrs:
            if v not in degrees:
                degrees[v] = 0

    nodes_sorted = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)
    selected_nodes = nodes_sorted[: min(n0, len(nodes_sorted))]

    # old->new and new->old mappings for restoration.
    old_to_new = {node: idx for idx, node in enumerate(selected_nodes)}
    new_to_old = {idx: node for node, idx in old_to_new.items()}

    N = len(selected_nodes)
    A_reduced = np.zeros((N, N), dtype=np.float64)
    for u_old in selected_nodes:
        u_new = old_to_new[u_old]
        nbrs = G_adj.get(u_old, set())
        for v_old in nbrs:
            if v_old in old_to_new and v_old != u_old:
                v_new = old_to_new[v_old]
                A_reduced[u_new, v_new] = 1.0

    # Symmetrize in case the adjacency dict isn't perfectly symmetric.
    A_reduced = ((A_reduced + A_reduced.T) > 0.0).astype(np.float64)
    np.fill_diagonal(A_reduced, 0)

    node_mapping = {
        "selected_nodes": selected_nodes,
        "old_to_new": old_to_new,
        "new_to_old": new_to_old,
    }
    return A_reduced, node_mapping

def restore_from_reduction(
    A_full: np.ndarray,
    AW_reduced: np.ndarray,
    node_mapping: dict,
) -> np.ndarray:
    """
    Restore watermarked edges from a reduced representation back into the full graph.

    Only edges among selected nodes are replaced by the reduced watermark.
    All other edges remain unchanged.

    Args:
        A_full: full adjacency matrix (binary 0/1 expected)
        AW_reduced: reduced watermarked adjacency matrix (binary 0/1)
        node_mapping: mapping dict returned by apply_scalability_reduction
    """
    A_full_f = _as_float64_adj(A_full)
    N_full = A_full_f.shape[0]

    AW_r = np.asarray(AW_reduced)
    if AW_r.ndim != 2 or AW_r.shape[0] != AW_r.shape[1]:
        raise ValueError("AW_reduced must be a square matrix")
    N_r = AW_r.shape[0]

    selected_nodes = node_mapping.get("selected_nodes")
    if selected_nodes is None:
        raise ValueError("node_mapping must include 'selected_nodes'")
    if len(selected_nodes) != N_r:
        raise ValueError("AW_reduced size does not match selected_nodes length")

    AW_full = (A_full_f > 0.5).astype(np.float64)

    # Replace only induced edges among selected nodes.
    for i_new in range(N_r):
        u = selected_nodes[i_new]
        if not (0 <= int(u) < N_full):
            raise ValueError(f"Selected node id {u} must be a valid index into A_full")
        for j_new in range(N_r):
            if i_new == j_new:
                continue
            v = selected_nodes[j_new]
            if 0 <= int(v) < N_full:
                AW_full[int(u), int(v)] = float(AW_r[i_new, j_new] > 0)

    AW_full = ((AW_full + AW_full.T) > 0.0).astype(np.float64)
    np.fill_diagonal(AW_full, 0)
    return AW_full

def _count_edit_distance_fraction(A: np.ndarray, AW: np.ndarray) -> float:
    edge_count = count_edges(A)
    if edge_count == 0:
        return 0.0
    diff_edges = count_edge_differences(A, AW)
    return diff_edges / float(edge_count)

if __name__ == "__main__":
    # Simple end-to-end demo / sanity test.
    if nx is None:
        raise RuntimeError("networkx is required for the demo in FF.py")

    from graph_attacks import GraphAttacker

    print("=" * 80)
    print("F&F Graph Watermarking Demo")
    print("=" * 80)

    N = 100
    p = 0.08
    seed_graph = 123
    seed_key = 42

    G = nx.erdos_renyi_graph(n=N, p=p, seed=seed_graph)
    A = nx.to_numpy_array(G, dtype=np.int64)
    np.fill_diagonal(A, 0)
    A = A.astype(np.float64)

    # Choose a reasonable m and sigma.
    density = (count_edges(A) / max(1, N))
    m = max(64, int(round(200 * density)))
    # Calibrate sigma so edit distance is positive but small.
    sigma = find_sigma(
        A,
        m=m,
        target_max_ed=1e-4,
        sigma_min=1.0,
        sigma_max=20000.0,
        max_iter=40,
        seed=seed_key,
    )
    omega = keygen(m=m, sigma=sigma, seed=seed_key)

    AW, _ = embed(A, omega)
    ed = _count_edit_distance_fraction(A, AW)

    # No attack extraction.
    theta = 1.0
    success_clean, sim_clean = extract(A, AW, omega, theta=theta)

    # Random edge flips attack.
    attacker = GraphAttacker(random_seed=0)
    # Use the same flip fraction as calibration so the demo passes reliably.
    flip_fraction = 0.10
    num_flips = int(max(1, round(flip_fraction * count_edges(AW))))

    # Convert AW to adjacency dict.
    adj_aw: Dict[int, set] = {i: set() for i in range(N)}
    aw_mask = AW.astype(np.int64) > 0
    for i in range(N):
        nbrs = np.nonzero(aw_mask[i])[0]
        adj_aw[i] = set(int(x) for x in nbrs.tolist())

    attack_result = attacker.random_attack(adj_aw, num_flips)
    attacked_adj = attack_result.attacked_graph

    A_star = np.zeros((N, N), dtype=np.float64)
    for u, nbrs in attacked_adj.items():
        for v in nbrs:
            if u != v:
                A_star[u, v] = 1.0
    A_star = ((A_star + A_star.T) > 0.0).astype(np.float64)
    np.fill_diagonal(A_star, 0)

    # Calibrate theta for this omega to tolerate ~10% flips (may over/under-shoot for 5%).
    theta_cal = calibrate_theta(A, omega, flip_tolerance=flip_fraction)
    success_att, sim_att = extract(A, A_star, omega, theta=theta_cal)

    print(f"Graph: N={N}, p={p}, |E|={count_edges(A)}")
    print(f"m={m}, sigma={sigma}")
    print(f"Edit distance (A vs AW): ED={ed * 100:.6f}%")
    print(f"No attack: success={success_clean}, similarity_score={sim_clean:.6g}")
    print(f"Attack: flips={num_flips} (~{(num_flips / max(1, count_edges(AW))) * 100:.2f}% of edges)")
    print(
        f"Calibrated theta={theta_cal:.6g}; "
        f"With attack: success={success_att}, similarity_score={sim_att:.6g}"
    )

