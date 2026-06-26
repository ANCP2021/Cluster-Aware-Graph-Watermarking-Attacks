from __future__ import annotations
from pathlib import Path
import time
import math
import json
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np
from suitability import read_graph_from_file
from graph_attacks import GraphAttacker
from graph_clustering import GraphClusterer

from FF.FF import (
    keygen,
    embed,
    extract,
    find_sigma,
    apply_scalability_reduction,
    restore_from_reduction,
)

# Configuration block
GRAPH_FILE = "../as-caida20071105.txt"  # Same graph file as TGW pipeline
N0 = 10000  # Scalability reduction threshold
RNG_SEED = 12345
CLUSTERING_METHODS = ["greedy_modularity", "label_propagation", "leiden", "infomap"]
THETA_CALIBRATION_RUNS = 20
FLIP_TOLERANCE = 0.10

Adjacency = Dict[int, Set[int]]

def _graph_to_adjacency_dict(graph) -> Adjacency:
    """Convert a NetworkX graph to adjacency list dictionary."""
    adj_dict: Adjacency = {}
    for node in graph.nodes():
        adj_dict[node] = set()
    for u, v in graph.edges():
        if u != v:
            adj_dict[u].add(v)
            adj_dict[v].add(u)
    return adj_dict

def _adjacency_dict_to_edge_set(adj_dict: Adjacency) -> Set[Tuple[int, int]]:
    """Convert adjacency dictionary to set of edges (undirected, normalized as (min, max))."""
    edges: Set[Tuple[int, int]] = set()
    for u, neighbors in adj_dict.items():
        for v in neighbors:
            if u != v:
                edges.add((min(u, v), max(u, v)))
    return edges

def calculate_edit_distance(adj_original: Adjacency, adj_attacked: Adjacency) -> float:
    """
    Calculate graph edit distance as percentage of edges that differ.
    ED = |E_original XOR E_attacked| / |E_original| * 100%
    """
    edges_original = _adjacency_dict_to_edge_set(adj_original)
    edges_attacked = _adjacency_dict_to_edge_set(adj_attacked)
    symmetric_diff = edges_original.symmetric_difference(edges_attacked)
    if len(edges_original) == 0:
        return 0.0
    return (len(symmetric_diff) / len(edges_original)) * 100.0

def compute_dk2_series(adj_dict: Adjacency) -> Dict[Tuple[int, int], int]:
    """Compute dk-2 series (joint degree distribution) for a graph."""
    degrees = {node: len(neighbors) for node, neighbors in adj_dict.items()}
    dk2_counts: Dict[Tuple[int, int], int] = {}
    for u, neighbors in adj_dict.items():
        deg_u = degrees[u]
        for v in neighbors:
            if u != v:
                deg_v = degrees[v]
                deg_pair = (min(deg_u, deg_v), max(deg_u, deg_v))
                dk2_counts[deg_pair] = dk2_counts.get(deg_pair, 0) + 1
    return {k: v // 2 for k, v in dk2_counts.items()}

def calculate_dk2_deviation(adj_original: Adjacency, adj_attacked: Adjacency) -> float:
    """Calculate dk-2 deviation: normalized Euclidean distance between joint degree distributions."""
    dk2_original = compute_dk2_series(adj_original)
    dk2_attacked = compute_dk2_series(adj_attacked)

    all_degree_pairs = set(dk2_original.keys()) | set(dk2_attacked.keys())
    if not all_degree_pairs:
        return 0.0

    total_edges_original = sum(dk2_original.values())
    total_edges_attacked = sum(dk2_attacked.values())

    vec_original: List[float] = []
    vec_attacked: List[float] = []

    for deg_pair in sorted(all_degree_pairs):
        count_orig = dk2_original.get(deg_pair, 0)
        count_att = dk2_attacked.get(deg_pair, 0)
        vec_original.append((count_orig / total_edges_original) if total_edges_original > 0 else 0.0)
        vec_attacked.append((count_att / total_edges_attacked) if total_edges_attacked > 0 else 0.0)

    vec_original_arr = np.array(vec_original, dtype=np.float64)
    vec_attacked_arr = np.array(vec_attacked, dtype=np.float64)

    norm_original = float(np.linalg.norm(vec_original_arr))
    if norm_original == 0:
        return 0.0

    diff = vec_original_arr - vec_attacked_arr
    euclidean_distance = float(np.linalg.norm(diff))
    return euclidean_distance / norm_original

def calculate_global_clustering_coefficient(adj_dict: Adjacency) -> float:
    """Calculate global clustering coefficient (transitivity)."""
    nodes = list(adj_dict.keys())
    if len(nodes) < 3:
        return 0.0

    triangles = 0
    triples = 0

    for u in nodes:
        neighbors_u = adj_dict.get(u, set())
        if len(neighbors_u) < 2:
            continue

        neighbors_list = list(neighbors_u)
        for i in range(len(neighbors_list)):
            v = neighbors_list[i]
            neighbors_v = adj_dict.get(v, set())
            for j in range(i + 1, len(neighbors_list)):
                w = neighbors_list[j]
                if w in neighbors_v:
                    triangles += 1
                triples += 1

    triangles = triangles // 3
    if triples == 0:
        return 0.0

    return float((3.0 * triangles) / triples)

def calculate_clustering_coefficient_change(adj_original: Adjacency, adj_attacked: Adjacency) -> float:
    """Relative change in global clustering coefficient."""
    cc_original = calculate_global_clustering_coefficient(adj_original)
    cc_attacked = calculate_global_clustering_coefficient(adj_attacked)

    if cc_original == 0.0:
        if cc_attacked == 0.0:
            return 0.0
        return float("inf")

    return float(((cc_attacked - cc_original) / cc_original) * 100.0)

def count_edges_from_adj_dict(adj: Adjacency) -> int:
    return sum(len(neighbors) for neighbors in adj.values()) // 2

def adj_dict_to_matrix(adj: Adjacency, n: Optional[int] = None) -> np.ndarray:
    """Convert an undirected adjacency dict to a float64 adjacency matrix with 0 diagonal."""
    if not adj:
        raise ValueError("adj_dict is empty")
    if n is None:
        n = max(adj.keys()) + 1
    A = np.zeros((n, n), dtype=np.float64)
    for u, nbrs in adj.items():
        for v in nbrs:
            if u != v:
                A[u, v] = 1.0
    # Symmetrize + clean diagonal (attacks should preserve symmetry, but be safe)
    A = ((A + A.T) > 0.0).astype(np.float64)
    np.fill_diagonal(A, 0.0)
    return A

def matrix_to_adj_dict(A: np.ndarray) -> Adjacency:
    """Convert an adjacency matrix to an undirected adjacency dict."""
    A_f = np.asarray(A, dtype=np.float64)
    if A_f.ndim != 2 or A_f.shape[0] != A_f.shape[1]:
        raise ValueError("A must be square")
    n = A_f.shape[0]
    adj: Adjacency = {i: set() for i in range(n)}
    mask = A_f > 0.5
    for i in range(n):
        js = np.nonzero(mask[i])[0]
        for j in js:
            if i != j:
                adj[i].add(int(j))
    # Ensure symmetry
    for i in range(n):
        for j in list(adj[i]):
            if i not in adj.get(j, set()):
                adj[j].add(i)
    for i in range(n):
        adj[i].discard(i)
    return adj

def build_reduced_matrix_from_adj(
    adj_full: Adjacency,
    selected_nodes: List[int],
    old_to_new: Dict[int, int],
) -> np.ndarray:
    """Build induced reduced adjacency matrix for extraction from attacked full adjacency dict."""
    N_r = len(selected_nodes)
    A_r = np.zeros((N_r, N_r), dtype=np.float64)
    for u_old in selected_nodes:
        u_new = old_to_new[u_old]
        for v_old in adj_full.get(u_old, set()):
            if v_old == u_old:
                continue
            v_new = old_to_new.get(v_old)
            if v_new is None:
                continue
            A_r[u_new, v_new] = 1.0
    A_r = ((A_r + A_r.T) > 0.0).astype(np.float64)
    np.fill_diagonal(A_r, 0.0)
    return A_r

def run_pipeline():
    graph_path = Path(GRAPH_FILE).expanduser()
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph file '{graph_path}' does not exist. Update GRAPH_FILE.")

    print("Graph Watermarking with F&F (Fast & Fourier)")
    print(f"Graph file: {graph_path}")

    t0_total = time.time()
    host_graph = read_graph_from_file(str(graph_path))
    print(
        f"Loaded host graph: |V|={host_graph.number_of_nodes()}, |E|={host_graph.number_of_edges()}"
    )

    # Adjacency dict + reindex to contiguous node ids [0..n-1]
    host_adj_raw = _graph_to_adjacency_dict(host_graph)
    nodes_sorted = sorted(host_adj_raw.keys())
    node_to_new = {old: i for i, old in enumerate(nodes_sorted)}
    host_adj_dict: Adjacency = {node_to_new[u]: set() for u in nodes_sorted}
    for u_old, nbrs in host_adj_raw.items():
        u_new = node_to_new[u_old]
        host_adj_dict[u_new] = {node_to_new[v] for v in nbrs if v in node_to_new and v != u_old}

    n_nodes = len(host_adj_dict)
    num_edges = count_edges_from_adj_dict(host_adj_dict)
    print(f"Converted host graph to adjacency dict: {n_nodes} nodes, {num_edges} edges")

    # Step 2: Build adjacency matrix (with scalability reduction if needed)
    using_reduction = n_nodes > N0
    node_mapping: Optional[dict] = None

    A_full = adj_dict_to_matrix(host_adj_dict, n=n_nodes)

    if using_reduction:
        A_work, node_mapping = apply_scalability_reduction(host_adj_dict, n0=N0)
        selected_nodes = node_mapping["selected_nodes"]
        old_to_new = node_mapping["old_to_new"]
        reduced_n = int(A_work.shape[0])
        reduced_edges = int(np.sum(np.triu(A_work > 0.5, k=1)))
        print(f"Scalability reduction applied: N -> {reduced_n} nodes")
    else:
        A_work = A_full
        selected_nodes = None
        old_to_new = None
        reduced_n = n_nodes
        reduced_edges = int(np.sum(np.triu(A_work > 0.5, k=1)))
        print("No scalability reduction needed")

    # Step 3: Calibrate parameters and embed watermark
    # key length m proportional to density (density = |E|/|V| of working graph).
    density = reduced_edges / float(reduced_n) if reduced_n > 0 else 0.0
    m = max(50, int(round(density * 10.0)))
    print(f"Using watermark key length m={m} (density={density:.6g})")

    sigma_time_start = time.time()
    sigma = find_sigma(A_work, m=m, target_max_ed=1e-4, seed=RNG_SEED)
    sigma_search_time = time.time() - sigma_time_start
    print(f"Chosen sigma={sigma} (sigma search time {sigma_search_time:.2f}s)")

    omega = keygen(m=m, sigma=sigma, seed=RNG_SEED)

    embed_time_start = time.time()
    AW_work, embed_context = embed(A_work, omega)
    embed_time = time.time() - embed_time_start

    AW_work = np.asarray(AW_work, dtype=np.float64)

    if using_reduction and node_mapping is not None:
        # Restore watermarked edges back to full graph for attack purposes.
        AW_full = restore_from_reduction(A_full, AW_work, node_mapping)
    else:
        AW_full = AW_work

    watermarked_adj_dict = matrix_to_adj_dict(AW_full)
    watermarked_num_edges = count_edges_from_adj_dict(watermarked_adj_dict)

    embed_ed = calculate_edit_distance(host_adj_dict, watermarked_adj_dict)
    print(
        f"Embedded watermark: watermarked |E|={watermarked_num_edges}, ED(host->watermarked)={embed_ed:.6f}%"
    )
    print(f"Embed time: {embed_time:.2f}s (excluding sigma search)")

    # Step 4: Calibrate theta (multi-run random attack realizations)
    print()
    print("=" * 72)
    print("Theta calibration (multi-run random flips)")
    print("=" * 72)

    theta_values: List[float] = []
    theta_cal_start = time.time()

    num_flips_theta = max(1, int(round(FLIP_TOLERANCE * watermarked_num_edges)))

    attacker_for_theta = GraphAttacker(random_seed=None)

    for i in range(THETA_CALIBRATION_RUNS):
        attack_result = attacker_for_theta.random_attack(watermarked_adj_dict, num_flips_theta)
        attacked_full_adj = attack_result.attacked_graph

        if using_reduction and node_mapping is not None and selected_nodes is not None and old_to_new is not None:
            A_attacked_work = build_reduced_matrix_from_adj(
                attacked_full_adj, selected_nodes=selected_nodes, old_to_new=old_to_new
            )
        else:
            A_attacked_work = adj_dict_to_matrix(attacked_full_adj, n=reduced_n)

        # Extract similarity_score; success depends on theta, but similarity_score is the raw distance/reference ratio.
        _, sim = extract(A_work, A_attacked_work, omega, theta=0.0)
        theta_values.append(sim)

        print(f"  theta run {i + 1}/{THETA_CALIBRATION_RUNS}: similarity_score={sim}")

    theta_cal_time = time.time() - theta_cal_start

    finite_theta_values = [t for t in theta_values if np.isfinite(t)]
    worst_theta = max(finite_theta_values) if finite_theta_values else float("inf")
    theta = float("inf") if not np.isfinite(worst_theta) else float(worst_theta * 1.05)

    print(
        f"Calibrated theta={theta} from {THETA_CALIBRATION_RUNS} runs "
        f"(min={min(theta_values) if theta_values else None}, max={max(theta_values) if theta_values else None}); "
        f"theta calibration time {theta_cal_time:.2f}s"
    )

    # Step 5: Verify extraction (no attack)
    print()
    print("=" * 72)
    print("Extraction verification (no attack)")
    print("=" * 72)

    success_init, sim_init = extract(A_work, AW_work, omega, theta=theta)
    print(f"  initial extraction success: {success_init}, similarity_score={sim_init}")
    if not success_init:
        raise RuntimeError("F&F extraction failed even under no-attack conditions.")

    # Step 6: Attack robustness sweep (structurally mirroring TGW pipeline)
    print()
    print("=" * 72)
    print("Attack Robustness Testing (F&F)")
    print("=" * 72)

    # Use full watermarked edge count for flip levels, mirroring TGW pipeline.
#     max_flips = int(watermarked_num_edges * 0.001)  # 0.1% edges
    flip_pct_increment = 0.005   # 0.5% of edges
    flip_pct_max = 0.15          # 15% of edges
    flip_increment = max(1, int(round(flip_pct_increment * watermarked_num_edges)))
    max_flips = int(watermarked_num_edges * flip_pct_max)
    print(f"Flip level sweep: start at 1, increment by {flip_increment}, until {max_flips}")
    print(f"Iterations per flip level: 10")
    print(f"Clustering methods to test: {CLUSTERING_METHODS}")

    # Initialize attacker
    attacker = GraphAttacker(random_seed=None)

    # Results structure matches TGW: results[clustering_method][attack_type] = [ ... per flip-level summaries ... ]
    results: Dict[str, Dict[str, List[dict]]] = {}
    clustering_info: Dict[str, dict] = {}

    results["none"] = {
        "random": [],
        "intra_add_inter_remove": [],
        "intra_remove_inter_add": [],
    }

    # Helper to build attacked reduced matrix
    def attacked_to_reduced_matrix(attacked_full_adj: Adjacency) -> np.ndarray:
        if using_reduction and node_mapping is not None and selected_nodes is not None and old_to_new is not None:
            return build_reduced_matrix_from_adj(
                attacked_full_adj, selected_nodes=selected_nodes, old_to_new=old_to_new
            )
        return adj_dict_to_matrix(attacked_full_adj, n=reduced_n)

    # Random attack first ("none" clustering)
    if max_flips > 0:
        num_flips = min(1, max_flips)
        while num_flips <= max_flips:
            print(f"Random attack flip level: {num_flips} edges")
            successes = 0

            edit_distances: List[float] = []
            dk2_deviations: List[float] = []
            clustering_changes: List[float] = []
            similarity_scores: List[float] = []
            execution_times: List[float] = []

            iterations_data: List[dict] = []

            attack_clustering_time = 0.0

            for iteration in range(10):
                iteration_data = {
                    "iteration": iteration + 1,
                    "num_flips": num_flips,
                    "flip_percentage": 0.0,
                    "success": False,
                    "similarity_score": 0.0,
                    "edit_distance": 0.0,
                    "dk2_deviation": 0.0,
                    "clustering_coefficient_change": 0.0,
                    "execution_time": 0.0,
                    "clustering_time": 0.0,
                    "total_execution_time": 0.0,
                    "error": None,
                }

                try:
                    attack_result = attacker.random_attack(watermarked_adj_dict, num_flips)
                    attacked_full_adj = attack_result.attacked_graph

                    exec_time = attack_result.execution_time
                    execution_times.append(exec_time)
                    iteration_data["execution_time"] = exec_time
                    iteration_data["total_execution_time"] = exec_time + attack_clustering_time

                    edit_dist = calculate_edit_distance(watermarked_adj_dict, attacked_full_adj)
                    edit_distances.append(edit_dist)
                    iteration_data["edit_distance"] = edit_dist

                    dk2_dev = calculate_dk2_deviation(watermarked_adj_dict, attacked_full_adj)
                    dk2_deviations.append(dk2_dev)
                    iteration_data["dk2_deviation"] = dk2_dev

                    cc_change = calculate_clustering_coefficient_change(watermarked_adj_dict, attacked_full_adj)
                    clustering_changes.append(cc_change)
                    iteration_data["clustering_coefficient_change"] = "inf" if cc_change == float("inf") else cc_change

                    A_attacked_work = attacked_to_reduced_matrix(attacked_full_adj)

                    success, sim = extract(A_work, A_attacked_work, omega, theta=theta)
                    similarity_scores.append(sim)
                    iteration_data["similarity_score"] = sim
                    iteration_data["success"] = success

                    if success:
                        successes += 1

                    print(
                        f"    Iteration {iteration + 1}: {'SUCCESS' if success else 'FAILED'} "
                        f"(ED: {edit_dist:.4f}%, dk-2: {dk2_dev:.6f}, CC: {iteration_data['clustering_coefficient_change']})"
                    )
                except Exception as e:
                    iteration_data["error"] = str(e)
                    edit_distances.append(0.0)
                    dk2_deviations.append(0.0)
                    clustering_changes.append(0.0)
                    similarity_scores.append(0.0)
                    execution_times.append(0.0)
                    iteration_data["total_execution_time"] = attack_clustering_time

                flip_pct = (num_flips / watermarked_num_edges) * 100.0
                iteration_data["flip_percentage"] = flip_pct
                iterations_data.append(iteration_data)

            success_rate = (successes / 10) * 100.0
            flip_pct = (num_flips / watermarked_num_edges) * 100.0

            avg_edit_distance = sum(edit_distances) / len(edit_distances) if edit_distances else 0.0
            min_edit_distance = min(edit_distances) if edit_distances else 0.0
            max_edit_distance = max(edit_distances) if edit_distances else 0.0

            avg_dk2_deviation = sum(dk2_deviations) / len(dk2_deviations) if dk2_deviations else 0.0
            min_dk2_deviation = min(dk2_deviations) if dk2_deviations else 0.0
            max_dk2_deviation = max(dk2_deviations) if dk2_deviations else 0.0

            finite_cc = [cc for cc in clustering_changes if cc != float("inf")]
            if finite_cc:
                avg_cc = sum(finite_cc) / len(finite_cc)
                min_cc = min(finite_cc)
                max_cc = max(finite_cc)
                has_inf = any(cc == float("inf") for cc in clustering_changes)
            else:
                avg_cc = 0.0
                min_cc = 0.0
                max_cc = 0.0
                has_inf = any(cc == float("inf") for cc in clustering_changes)

            avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0.0
            min_execution_time = min(execution_times) if execution_times else 0.0
            max_execution_time = max(execution_times) if execution_times else 0.0
            total_attack_time = sum(execution_times) if execution_times else 0.0

            # Similarity stats (F&F-specific)
            finite_sims = [s for s in similarity_scores if np.isfinite(s)]
            if finite_sims:
                avg_sim = sum(finite_sims) / len(finite_sims)
                min_sim = min(finite_sims)
                max_sim = max(finite_sims)
            else:
                avg_sim = float("inf")
                min_sim = float("inf")
                max_sim = float("inf")

            results["none"]["random"].append(
                {
                    "flip_percentage": flip_pct,
                    "num_flips": num_flips,
                    "successes": successes,
                    "success_rate": success_rate,
                    "avg_edit_distance": avg_edit_distance,
                    "min_edit_distance": min_edit_distance,
                    "max_edit_distance": max_edit_distance,
                    "avg_dk2_deviation": avg_dk2_deviation,
                    "min_dk2_deviation": min_dk2_deviation,
                    "max_dk2_deviation": max_dk2_deviation,
                    "avg_clustering_change": avg_cc,
                    "min_clustering_change": min_cc,
                    "max_clustering_change": max_cc,
                    "has_inf_clustering": has_inf,
                    "avg_similarity_score": avg_sim,
                    "min_similarity_score": min_sim,
                    "max_similarity_score": max_sim,
                    "clustering_time": attack_clustering_time,
                    "avg_execution_time": avg_execution_time,
                    "min_execution_time": min_execution_time,
                    "max_execution_time": max_execution_time,
                    "total_attack_time": total_attack_time,
                    "avg_total_execution_time": avg_execution_time,
                    "min_total_execution_time": min_execution_time,
                    "max_total_execution_time": max_execution_time,
                    "total_execution_time": total_attack_time,
                    "iterations": iterations_data,
                }
            )

            print(
                f"    Success rate: {success_rate:.1f}% ({successes}/10) | "
                f"Sim: avg={avg_sim if np.isfinite(avg_sim) else 'inf'}; "
                f"ED avg={avg_edit_distance:.4f}%"
            )

            num_flips += flip_increment

    # Cluster-based attacks for each clustering method
    for clustering_method in CLUSTERING_METHODS:
        if GraphClusterer is None:
            # Missing optional dependency(s) (e.g., leidenalg) - mirror TGW behavior by
            # producing empty attack results for clustering methods.
            clustering_info[clustering_method] = {
                "performed": False,
                "num_clusters": None,
                "clustering_time": None,
                "error": "Graph clustering dependencies not installed.",
            }
            results[clustering_method] = {
                "random": [],
                "intra_add_inter_remove": [],
                "intra_remove_inter_add": [],
            }
            continue

        print()
        print("=" * 72)
        print(f"CLUSTER-BASED ATTACKS (Clustering method: {clustering_method})")
        print("=" * 72)

        print(f"Performing clustering using {clustering_method}...")
        clusterer = GraphClusterer(random_seed=RNG_SEED)
        clustering_result = None
        clustering_map: Optional[dict] = None
        clustering_time = 0.0

        try:
            clustering_result = clusterer.cluster_graph(watermarked_adj_dict, clustering_method)
            clustering_map = clustering_result.clustering_map
            clustering_time = clustering_result.execution_time
            print(f"  Clustering successful: {clustering_result.num_clusters} clusters")
            print(f"  Clustering time: {clustering_time:.4f}s")
            clustering_info[clustering_method] = {
                "performed": True,
                "num_clusters": clustering_result.num_clusters,
                "clustering_time": clustering_time,
            }
        except Exception as e:
            print(f"  Clustering failed: {e}. Skipping cluster-based attacks for {clustering_method}")
            clustering_info[clustering_method] = {
                "performed": False,
                "num_clusters": None,
                "clustering_time": None,
                "error": str(e),
            }
            results[clustering_method] = {
                "random": [],
                "intra_add_inter_remove": [],
                "intra_remove_inter_add": [],
            }
            continue

        results[clustering_method] = {
            "random": [],
            "intra_add_inter_remove": [],
            "intra_remove_inter_add": [],
        }

        if max_flips == 0:
            print("  Warning: max_flips=0, skipping attack tests")
            continue

        num_flips = min(1, max_flips)
        while num_flips <= max_flips:
            print(f"Flip level: {num_flips} edges")
            for attack_type in ["intra_add_inter_remove", "intra_remove_inter_add"]:
                print(f"  {attack_type.replace('_', ' ').title()}:")

                successes = 0
                edit_distances: List[float] = []
                dk2_deviations: List[float] = []
                clustering_changes: List[float] = []
                similarity_scores: List[float] = []
                execution_times: List[float] = []
                iterations_data: List[dict] = []

                attack_clustering_time = clustering_time

                for iteration in range(10):
                    iteration_data = {
                        "iteration": iteration + 1,
                        "num_flips": num_flips,
                        "flip_percentage": 0.0,
                        "success": False,
                        "similarity_score": 0.0,
                        "edit_distance": 0.0,
                        "dk2_deviation": 0.0,
                        "clustering_coefficient_change": 0.0,
                        "execution_time": 0.0,
                        "clustering_time": attack_clustering_time,
                        "total_execution_time": 0.0,
                        "error": None,
                    }

                    try:
                        if attack_type == "intra_add_inter_remove":
                            attack_result = attacker.intra_add_inter_remove_attack(
                                watermarked_adj_dict, clustering_map, num_flips
                            )
                        else:
                            attack_result = attacker.intra_remove_inter_add_attack(
                                watermarked_adj_dict, clustering_map, num_flips
                            )

                        attacked_full_adj = attack_result.attacked_graph
                        exec_time = attack_result.execution_time

                        execution_times.append(exec_time)
                        iteration_data["execution_time"] = exec_time
                        iteration_data["total_execution_time"] = exec_time + attack_clustering_time

                        edit_dist = calculate_edit_distance(watermarked_adj_dict, attacked_full_adj)
                        edit_distances.append(edit_dist)
                        iteration_data["edit_distance"] = edit_dist

                        dk2_dev = calculate_dk2_deviation(watermarked_adj_dict, attacked_full_adj)
                        dk2_deviations.append(dk2_dev)
                        iteration_data["dk2_deviation"] = dk2_dev

                        cc_change = calculate_clustering_coefficient_change(watermarked_adj_dict, attacked_full_adj)
                        clustering_changes.append(cc_change)
                        iteration_data["clustering_coefficient_change"] = (
                            "inf" if cc_change == float("inf") else cc_change
                        )

                        A_attacked_work = attacked_to_reduced_matrix(attacked_full_adj)
                        success, sim = extract(A_work, A_attacked_work, omega, theta=theta)

                        similarity_scores.append(sim)
                        iteration_data["similarity_score"] = sim
                        iteration_data["success"] = success

                        if success:
                            successes += 1

                        print(
                            f"    Iteration {iteration + 1}: {'SUCCESS' if success else 'FAILED'} "
                            f"(ED: {edit_dist:.4f}%, dk-2: {dk2_dev:.6f}, CC: {iteration_data['clustering_coefficient_change']})"
                        )
                    except Exception as e:
                        iteration_data["error"] = str(e)
                        edit_distances.append(0.0)
                        dk2_deviations.append(0.0)
                        clustering_changes.append(0.0)
                        similarity_scores.append(0.0)
                        execution_times.append(0.0)
                        iteration_data["total_execution_time"] = attack_clustering_time

                    flip_pct = (num_flips / watermarked_num_edges) * 100.0
                    iteration_data["flip_percentage"] = flip_pct
                    iterations_data.append(iteration_data)

                success_rate = (successes / 10) * 100.0
                avg_edit_distance = sum(edit_distances) / len(edit_distances) if edit_distances else 0.0
                min_edit_distance = min(edit_distances) if edit_distances else 0.0
                max_edit_distance = max(edit_distances) if edit_distances else 0.0

                avg_dk2_deviation = sum(dk2_deviations) / len(dk2_deviations) if dk2_deviations else 0.0
                min_dk2_deviation = min(dk2_deviations) if dk2_deviations else 0.0
                max_dk2_deviation = max(dk2_deviations) if dk2_deviations else 0.0

                finite_cc = [cc for cc in clustering_changes if cc != float("inf")]
                if finite_cc:
                    avg_cc = sum(finite_cc) / len(finite_cc)
                    min_cc = min(finite_cc)
                    max_cc = max(finite_cc)
                    has_inf = any(cc == float("inf") for cc in clustering_changes)
                else:
                    avg_cc = 0.0
                    min_cc = 0.0
                    max_cc = 0.0
                    has_inf = any(cc == float("inf") for cc in clustering_changes)

                avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0.0
                min_execution_time = min(execution_times) if execution_times else 0.0
                max_execution_time = max(execution_times) if execution_times else 0.0
                total_attack_time = sum(execution_times) if execution_times else 0.0

                finite_sims = [s for s in similarity_scores if np.isfinite(s)]
                if finite_sims:
                    avg_sim = sum(finite_sims) / len(finite_sims)
                    min_sim = min(finite_sims)
                    max_sim = max(finite_sims)
                else:
                    avg_sim = float("inf")
                    min_sim = float("inf")
                    max_sim = float("inf")

                total_execution_times = [d["total_execution_time"] for d in iterations_data]
                avg_total_execution_time = (
                    sum(total_execution_times) / len(total_execution_times) if total_execution_times else 0.0
                )
                min_total_execution_time = (
                    min(total_execution_times) if total_execution_times else 0.0
                )
                max_total_execution_time = (
                    max(total_execution_times) if total_execution_times else 0.0
                )
                total_execution_time = sum(total_execution_times) if total_execution_times else 0.0

                flip_pct = (num_flips / watermarked_num_edges) * 100.0

                results[clustering_method][attack_type].append(
                    {
                        "flip_percentage": flip_pct,
                        "num_flips": num_flips,
                        "successes": successes,
                        "success_rate": success_rate,
                        "avg_edit_distance": avg_edit_distance,
                        "min_edit_distance": min_edit_distance,
                        "max_edit_distance": max_edit_distance,
                        "avg_dk2_deviation": avg_dk2_deviation,
                        "min_dk2_deviation": min_dk2_deviation,
                        "max_dk2_deviation": max_dk2_deviation,
                        "avg_clustering_change": avg_cc,
                        "min_clustering_change": min_cc,
                        "max_clustering_change": max_cc,
                        "has_inf_clustering": has_inf,
                        "avg_similarity_score": avg_sim,
                        "min_similarity_score": min_sim,
                        "max_similarity_score": max_sim,
                        "clustering_time": attack_clustering_time,
                        "avg_execution_time": avg_execution_time,
                        "min_execution_time": min_execution_time,
                        "max_execution_time": max_execution_time,
                        "total_attack_time": total_attack_time,
                        "avg_total_execution_time": avg_total_execution_time,
                        "min_total_execution_time": min_total_execution_time,
                        "max_total_execution_time": max_total_execution_time,
                        "total_execution_time": total_execution_time,
                        "iterations": iterations_data,
                    }
                )

                print(
                    f"    Success rate: {success_rate:.1f}% ({successes}/10) | "
                    f"Sim avg={avg_sim if np.isfinite(avg_sim) else 'inf'}"
                )

            num_flips += flip_increment

    print()
    print("Summary:")
    print("=" * 72)
    
    # First, random attack (no clustering)
    if "none" in results and results["none"]["random"]:
        print("Random Attack (No clustering):")
        print("-" * 72)
        for result in results["none"]["random"]:
            cc_str = f"{result['avg_clustering_change']:.4f}%"
            if result.get("has_inf_clustering", False):
                cc_str += " (some inf)"

            avg_similarity_score = result.get("avg_similarity_score", float("inf"))
            sim_str = (
                f"{avg_similarity_score:.4f}"
                if np.isfinite(avg_similarity_score)
                else "inf"
            )

            time_val = result.get("avg_execution_time", 0.0)
            print(
                f"  {result['num_flips']:4d} edges ({result['flip_percentage']:6.4f}%): "
                f"{result['success_rate']:5.1f}% success rate, "
                f"ED: avg={result['avg_edit_distance']:.4f}%, "
                f"dk-2: avg={result['avg_dk2_deviation']:.6f}, "
                f"CC: {cc_str}, "
                f"Sim: {sim_str}, "
                f"Time: avg={time_val:.4f}s"
            )
        print()

    # Then, cluster-based attacks for each clustering method
    for clustering_method in CLUSTERING_METHODS:
        if clustering_method not in results:
            continue

        for attack_type in ["intra_add_inter_remove", "intra_remove_inter_add"]:
            if not results[clustering_method][attack_type]:
                continue

            print(f"{attack_type.replace('_', ' ').title()} Attack (Clustering: {clustering_method}):")
            print("-" * 72)
            for result in results[clustering_method][attack_type]:
                cc_str = f"{result['avg_clustering_change']:.4f}%"
                if result.get("has_inf_clustering", False):
                    cc_str += " (some inf)"

                avg_similarity_score = result.get("avg_similarity_score", float("inf"))
                sim_str = (
                    f"{avg_similarity_score:.4f}"
                    if np.isfinite(avg_similarity_score)
                    else "inf"
                )

                time_val = result.get("avg_total_execution_time", 0.0)
                print(
                    f"  {result['num_flips']:4d} edges ({result['flip_percentage']:6.4f}%): "
                    f"{result['success_rate']:5.1f}% success rate, "
                    f"ED: avg={result['avg_edit_distance']:.4f}%, "
                    f"dk-2: avg={result['avg_dk2_deviation']:.6f}, "
                    f"CC: {cc_str}, "
                    f"Sim: {sim_str}, "
                    f"Time: avg={time_val:.4f}s"
                )
            print()

    # Ensure clustering_info contains entries for all methods
    for clustering_method in CLUSTERING_METHODS:
        if clustering_method not in clustering_info:
            clustering_info[clustering_method] = {
                "performed": False,
                "num_clusters": None,
                "clustering_time": None,
            }

    t_total = time.time() - t0_total

    output_data: Dict[str, Any] = {
        "configuration": {
            "scheme": "FF",
            "graph_file": str(graph_path),
            "m": m,
            "sigma": float(sigma),
            "theta": float(theta) if np.isfinite(theta) else "inf",
            "theta_calibration_runs": THETA_CALIBRATION_RUNS,
            "flip_tolerance": FLIP_TOLERANCE,
            "n0": N0,
            "scalability_reduction_applied": using_reduction,
            "clustering_methods": CLUSTERING_METHODS,
            "iterations_per_flip_level": 10,
            "flip_increment": flip_increment,
            "max_flips": max_flips,
        },
        "graph_statistics": {
            "num_nodes": n_nodes,
            "num_edges": num_edges,
            "reduced_num_nodes": reduced_n,
            "reduced_num_edges": reduced_edges,
            "watermarked_num_edges": watermarked_num_edges,
            "watermark_edit_distance": float(embed_ed),
        },
        "timing": {
            "sigma_search_time": float(sigma_search_time),
            "embed_time": float(embed_time),
            "theta_calibration_time": float(theta_cal_time),
            "total_setup_time": float(sigma_search_time + embed_time + theta_cal_time),
        },
        "clustering": clustering_info,
        "initial_extraction": {
            "success": bool(success_init),
            "similarity_score": float(sim_init) if np.isfinite(sim_init) else "inf",
        },
        "attack_results": results,
    }

    # Serialize to JSON
    def make_json_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_json_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_json_serializable(item) for item in obj]
        if isinstance(obj, float):
            if obj == float("inf"):
                return "inf"
            if obj == float("-inf"):
                return "-inf"
            if math.isnan(obj):
                return "nan"
            return obj
        if isinstance(obj, (int, str, bool)) or obj is None:
            return obj
        # JSON can't represent numpy scalar / other objects directly.
        if hasattr(obj, "item"):
            try:
                return obj.item()
            except Exception:
                pass
        return str(obj)

    json_data = make_json_serializable(output_data)
    output_file = graph_path.stem + "_FF_attack_results.json"
    output_path = graph_path.parent / output_file
    with open(output_path, "w") as f:
        json.dump(json_data, f, indent=2)

    print(f"Results saved to: {output_path}")
    print()

    # Mirror TGW's return value shape only loosely (pipelines are primarily for JSON outputs).
    return output_data

if __name__ == "__main__":
    run_pipeline()
