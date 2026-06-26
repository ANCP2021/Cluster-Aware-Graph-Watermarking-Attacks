from __future__ import annotations
from pathlib import Path
import os
import time
import math
from typing import Dict, Set, Tuple
import numpy as np
import json
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from TGW.TGW import GraphWatermarker, Adjacency
from suitability import read_graph_from_file
from graph_attacks import GraphAttacker
from graph_clustering import GraphClusterer

# Configuration variables
GRAPH_FILE = "../facebook_combined.txt"  # Update to your graph file path
GRAPH_KEY_SEED = 12345                    # Seed for deterministic graph key generation (or None for random)
P = 0.5                                   # Edge probability for watermark graph
DELTA = 0.3                               # Security parameter for uniqueness bounds
K = None                                  # Watermark graph size (None = auto-compute from n, p, delta)
# BUCKET_SIZE = 1                           # Degree bucket size for detection (1 = no bucketization)
BUCKET_SIZE = 10
APPROX_MATCH = False                      # Enable approximate NSD matching in detection
# APPROX_MATCH = True
THETA = 1.0                               # Overlap threshold for approximate matching [0,1]
# THETA = 0.75
# L = 0                                     # Maximum edge differences allowed (0 = strict, >0 = approximate)
L = 8
RNG_SEED = 12345                          # Seed for random operations (or None for nondeterministic)
CLUSTERING_METHODS = ['greedy_modularity', 'label_propagation', 'leiden', 'infomap']  # List of clustering methods to test
                                           # Random attack will run regardless; cluster-based attacks run for each method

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

def _adjacency_dict_to_edge_set(adj_dict: Adjacency) -> Set[tuple]:
    """Convert adjacency dictionary to set of edges (undirected, normalized as (min, max))."""
    edges = set()
    for u, neighbors in adj_dict.items():
        for v in neighbors:
            if u != v:
                # Normalize edge as (min, max) for undirected graph
                edge = (min(u, v), max(u, v))
                edges.add(edge)
    return edges


def calculate_edit_distance(adj_original: Adjacency, adj_attacked: Adjacency) -> float:
    """
    Calculate graph edit distance as percentage of edges that differ.
    
    ED(G_original, G_attacked) = |E_original XOR E_attacked| / |E_original| * 100%
    
    Where E_original XOR E_attacked is the symmetric difference (edges in one but not both).
    
    Args:
        adj_original: Original graph adjacency dictionary
        adj_attacked: Attacked graph adjacency dictionary
        
    Returns:
        Edit distance as percentage (0-100+)
    """
    edges_original = _adjacency_dict_to_edge_set(adj_original)
    edges_attacked = _adjacency_dict_to_edge_set(adj_attacked)
    
    # Symmetric difference: edges in one but not both
    symmetric_diff = edges_original.symmetric_difference(edges_attacked)
    
    # Calculate percentage
    if len(edges_original) == 0:
        return 0.0  # Avoid division by zero
    
    edit_distance_pct = (len(symmetric_diff) / len(edges_original)) * 100.0
    return edit_distance_pct


def compute_dk2_series(adj_dict: Adjacency) -> Dict[Tuple[int, int], int]:
    """
    Compute dk-2 series (joint degree distribution) for a graph.
    
    The dk-2 series counts the number of edges connecting nodes of degree d1 
    to nodes of degree d2. For undirected graphs, we count (d1, d2) and (d2, d1) 
    as the same, so we normalize to (min(d1, d2), max(d1, d2)).
    
    Args:
        adj_dict: Graph adjacency dictionary
        
    Returns:
        Dictionary mapping (degree1, degree2) tuples to edge counts
    """
    # Compute node degrees
    degrees = {node: len(neighbors) for node, neighbors in adj_dict.items()}
    
    # Count edges by degree pairs
    dk2_counts: Dict[Tuple[int, int], int] = {}
    
    for u, neighbors in adj_dict.items():
        deg_u = degrees[u]
        for v in neighbors:
            if u != v:
                deg_v = degrees[v]
                # Normalize to (min, max) for undirected graph
                deg_pair = (min(deg_u, deg_v), max(deg_u, deg_v))
                dk2_counts[deg_pair] = dk2_counts.get(deg_pair, 0) + 1
    
    # Each edge is counted twice (once from each endpoint), so divide by 2
    dk2_counts = {k: v // 2 for k, v in dk2_counts.items()}
    
    return dk2_counts


def calculate_dk2_deviation(adj_original: Adjacency, adj_attacked: Adjacency) -> float:
    """
    Calculate dk-2 deviation: normalized Euclidean distance between joint degree distributions.
    
    This measures how much the joint degree distribution (dk-2 series) changes between
    the original watermarked graph and the attacked graph.
    
    Args:
        adj_original: Original watermarked graph adjacency dictionary
        adj_attacked: Attacked graph adjacency dictionary
        
    Returns:
        Normalized Euclidean distance (0.0+)
    """
    # Compute dk-2 series for both graphs
    dk2_original = compute_dk2_series(adj_original)
    dk2_attacked = compute_dk2_series(adj_attacked)
    
    # Get all unique degree pairs from both graphs
    all_degree_pairs = set(dk2_original.keys()) | set(dk2_attacked.keys())
    
    if not all_degree_pairs:
        return 0.0  # Both graphs are empty
    
    # Create normalized vectors
    # Normalize by total number of edges in each graph
    total_edges_original = sum(dk2_original.values())
    total_edges_attacked = sum(dk2_attacked.values())
    
    # Build vectors for all degree pairs
    vec_original = []
    vec_attacked = []
    
    for deg_pair in sorted(all_degree_pairs):
        count_orig = dk2_original.get(deg_pair, 0)
        count_att = dk2_attacked.get(deg_pair, 0)
        
        # Normalize by total edges (probability distribution)
        if total_edges_original > 0:
            vec_original.append(count_orig / total_edges_original)
        else:
            vec_original.append(0.0)
            
        if total_edges_attacked > 0:
            vec_attacked.append(count_att / total_edges_attacked)
        else:
            vec_attacked.append(0.0)
    
    # Convert to numpy arrays
    vec_original = np.array(vec_original)
    vec_attacked = np.array(vec_attacked)
    
    # Compute normalized Euclidean distance
    # Normalized means we divide by the norm of the original distribution
    norm_original = np.linalg.norm(vec_original)
    if norm_original == 0:
        return 0.0
    
    diff = vec_original - vec_attacked
    euclidean_distance = np.linalg.norm(diff)
    normalized_distance = euclidean_distance / norm_original
    
    return float(normalized_distance)


def calculate_global_clustering_coefficient(adj_dict: Adjacency) -> float:
    """
    Calculate the global clustering coefficient (transitivity) of a graph.
    
    Global clustering coefficient = 3 * (number of triangles) / (number of connected triples)
    
    A triangle is a set of three nodes all connected to each other.
    A connected triple is a set of three nodes where at least two edges exist.
    
    Args:
        adj_dict: Graph adjacency dictionary
        
    Returns:
        Global clustering coefficient (0.0 to 1.0), or 0.0 if no triples exist
    """
    nodes = list(adj_dict.keys())
    if len(nodes) < 3:
        return 0.0
    
    triangles = 0
    triples = 0
    
    # Count triangles and triples
    for u in nodes:
        neighbors_u = adj_dict.get(u, set())
        if len(neighbors_u) < 2:
            continue
        
        # For each pair of neighbors of u, check if they're connected
        neighbors_list = list(neighbors_u)
        for i in range(len(neighbors_list)):
            v = neighbors_list[i]
            neighbors_v = adj_dict.get(v, set())
            for j in range(i + 1, len(neighbors_list)):
                w = neighbors_list[j]
                # Check if v and w are connected (forms a triangle)
                if w in neighbors_v:
                    triangles += 1
                # Count as a triple regardless (u-v-w path exists)
                triples += 1
    
    # Each triangle is counted 3 times (once for each node as the center)
    triangles = triangles // 3
    
    if triples == 0:
        return 0.0
    
    # Global clustering coefficient
    clustering_coeff = (3.0 * triangles) / triples
    return float(clustering_coeff)


def calculate_clustering_coefficient_change(adj_original: Adjacency, adj_attacked: Adjacency) -> float:
    """
    Calculate the relative change in global clustering coefficient.
    
    Relative change = (C_attacked - C_original) / C_original * 100%
    
    Where C_original and C_attacked are the global clustering coefficients.
    
    Args:
        adj_original: Original watermarked graph adjacency dictionary
        adj_attacked: Attacked graph adjacency dictionary
        
    Returns:
        Relative change as percentage (-100% to +infinity)
    """
    cc_original = calculate_global_clustering_coefficient(adj_original)
    cc_attacked = calculate_global_clustering_coefficient(adj_attacked)
    
    if cc_original == 0.0:
        # If original has no clustering, return 0 or a special value
        # For now, return 0 if attacked also has no clustering, otherwise indicate change
        if cc_attacked == 0.0:
            return 0.0
        else:
            # Original had no clustering, attacked has some
            return float('inf')  # or could return a large number
    
    relative_change = ((cc_attacked - cc_original) / cc_original) * 100.0
    return float(relative_change)


def run_pipeline():
    """Read host graph, embed watermark, and verify via extraction."""
    graph_path = Path(GRAPH_FILE).expanduser()
    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph file '{graph_path}' does not exist. "
            "Update GRAPH_FILE to point to your graph."
        )

    print("Graph Watermarking with Towards Graph Watermarks (TGW)")
    print(f"Graph file: {graph_path}")

    host_graph = read_graph_from_file(str(graph_path))
    print(f"Loaded host graph: |V|={host_graph.number_of_nodes()}, |E|={host_graph.number_of_edges()}")

    # Convert to adjacency dictionary format
    host_adj_dict = _graph_to_adjacency_dict(host_graph)
    n_nodes = len(host_adj_dict)
    num_edges = sum(len(neighbors) for neighbors in host_adj_dict.values()) // 2
    print(f"Converted host graph to adjacency dictionary format.")
    print(f"Graph: {n_nodes} nodes, {num_edges} edges")

    # Generate graph key (K_G)
    if GRAPH_KEY_SEED is not None:
        import random
        rng = random.Random(GRAPH_KEY_SEED)
        graph_key = bytes([rng.randint(0, 255) for _ in range(32)])
    else:
        graph_key = os.urandom(32)
    watermarker = GraphWatermarker(graph_key=graph_key)
    print(f"Initialized GraphWatermarker with graph key")

    # Generate user keypair for signature
    user_private_key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    user_public_key = user_private_key.public_key()
    user_public_pem = user_public_key.public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo
    )

    # Generate timestamp and signature
    T = int(time.time())
    signature = user_private_key.sign(
        str(T).encode("utf-8"),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
        hashes.SHA256(),
    )

    # Step 1: Generate seed (Omega_i)
    seed = watermarker.generate_seed(
        user_public_key_pem=user_public_pem,
        signed_timestamp=signature,
        timestamp=T,
        sig_scheme="RSA-PSS-SHA256",
    )
    print(f"Generated seed Omega_i")

    # Step 2: Generate watermark graph
    if K is None:
        # Auto-compute k based on uniqueness bounds
        if P == 0.5:
            k_required = math.ceil((2.0 + DELTA) * (math.log(n_nodes, 2)))
        else:
            q = 1.0 / max(P, 1.0 - P)
            k_required = math.ceil((2.0 + DELTA) * (math.log(n_nodes) / math.log(q)))
        k = k_required
    else:
        k = K
    
    Wi = watermarker.generate_watermark_graph(n=n_nodes, seed=seed, p=P, delta=DELTA, k=k)
    print(f"Generated watermark graph: k={Wi.k} nodes, p={Wi.p}, |E|={len(Wi.edges)} edges")

    # Step 3: Select watermark placement
    placement = watermarker.select_watermark_placement(host_adj_dict, seed, k=Wi.k)
    print(f"Selected watermark placement: {len(placement.X)} nodes")

    # Step 4: Embed watermark
    embed_result = watermarker.embed_watermark(
        host_adj_dict,
        placement=placement,
        Wi=Wi,
        connect_path=True,
        reassign_ids=True,
        seed=seed,
    )
    watermarked_adj_dict = embed_result.G_w
    watermarked_num_edges = sum(len(neighbors) for neighbors in watermarked_adj_dict.values()) // 2
    print(f"Embedded watermark. Watermarked graph: {len(watermarked_adj_dict)} nodes, {watermarked_num_edges} edges")

    # Detection/extraction stage (no attack)
    print()
    print("Extraction (no attack):")
    Wi_clean, placement_clean, SWi_edges, labels_clean = watermarker.reconstruct_clean_view(
        host_adj_dict, seed, k=Wi.k, p=P, delta=DELTA, bucket_size=BUCKET_SIZE
    )
    
    candidates = watermarker.build_candidate_lists(
        watermarked_adj_dict,
        labels_clean,
        k=Wi.k,
        bucket_size=BUCKET_SIZE,
        approx_match=APPROX_MATCH,
        theta=THETA,
    )
    
    pruned_candidates = watermarker.prune_candidates_by_connectivity(
        watermarked_adj_dict,
        candidates,
        SWi_edges,
        max_passes=5,
    )
    
    detection_result = watermarker.detect_watermark_subgraph(
        watermarked_adj_dict,
        SWi_edges,
        pruned_candidates,
        L=L,
    )
    
    success = detection_result is not None
    print(f"  Detection result: {'SUCCESS' if success else 'FAILED'}")
    if success:
        print(f"  Found watermark at nodes: {detection_result[:min(10, len(detection_result))]}...")
    print()

    # Random attack testing
    print("=" * 72)
    print("Attack Robustness Testing")
    print("=" * 72)
    print(f"Testing extraction success with incremental edge flips")
    
    max_flips = int(watermarked_num_edges * 0.001)  # 0.1% of total edges
    print(f"Starting at 1 flip, incrementing by 1 until {max_flips} flips (0.1% of edges)")
    
    print(f"Iterations per flip level: 10")
    print(f"Clustering methods to test: {CLUSTERING_METHODS}")
    print()

    # Initialize attacker
    attacker = GraphAttacker(random_seed=None)  # Use different seed for each iteration
    
    # Test from 5 flips, incrementing by 5, until 0.1% of total edges
    # Results structure: {clustering_method: {attack_type: [results]}}
    # For random attack, use "none" as clustering method
    results = {}
    # Store clustering information for each method
    clustering_info = {}
    flip_increment = 1
    
    # First, run random attack (doesn't depend on clustering)
    print("=" * 72)
    print("RANDOM ATTACK (No clustering required)")
    print("=" * 72)
    print()
    
    results["none"] = {
        "random": [],
        "intra_add_inter_remove": [],  # Will be empty
        "intra_remove_inter_add": []   # Will be empty
    }
    
    if max_flips > 0:
        num_flips = min(1, max_flips)
        while num_flips <= max_flips:
            print(f"Flip level: {num_flips} edges")
            print("-" * 72)
            
            # Test random attack only
            attack_type = "random"
            print(f"  {attack_type.replace('_', ' ').title()}:")
            successes = 0
            edit_distances = []
            dk2_deviations = []
            clustering_changes = []
            execution_times = []
            iterations_data = []
            
            # Clustering time is 0 for random attack
            attack_clustering_time = 0.0
            
            for iteration in range(10):
                # Apply attack
                iteration_data = {
                    "iteration": iteration + 1,
                    "num_flips": num_flips,
                    "flip_percentage": 0.0,
                    "success": False,
                    "edit_distance": 0.0,
                    "dk2_deviation": 0.0,
                    "clustering_coefficient_change": 0.0,
                    "execution_time": 0.0,
                    "clustering_time": 0.0,
                    "total_execution_time": 0.0,
                    "error": None
                }
                
                try:
                    attack_result = attacker.random_attack(watermarked_adj_dict, num_flips)
                    attacked_adj_dict = attack_result.attacked_graph
                    
                    exec_time = attack_result.execution_time
                    execution_times.append(exec_time)
                    iteration_data["execution_time"] = exec_time
                    iteration_data["total_execution_time"] = exec_time
                    
                    edit_dist = calculate_edit_distance(watermarked_adj_dict, attacked_adj_dict)
                    edit_distances.append(edit_dist)
                    iteration_data["edit_distance"] = edit_dist
                    
                    dk2_dev = calculate_dk2_deviation(watermarked_adj_dict, attacked_adj_dict)
                    dk2_deviations.append(dk2_dev)
                    iteration_data["dk2_deviation"] = dk2_dev
                    
                    cc_change = calculate_clustering_coefficient_change(watermarked_adj_dict, attacked_adj_dict)
                    clustering_changes.append(cc_change)
                    if cc_change == float('inf'):
                        iteration_data["clustering_coefficient_change"] = "inf"
                    else:
                        iteration_data["clustering_coefficient_change"] = cc_change
                    
                    # Try detection
                    Wi_clean, placement_clean, SWi_edges, labels_clean = watermarker.reconstruct_clean_view(
                        host_adj_dict, seed, k=Wi.k, p=P, delta=DELTA, bucket_size=BUCKET_SIZE
                    )
                    
                    candidates = watermarker.build_candidate_lists(
                        attacked_adj_dict,
                        labels_clean,
                        k=Wi.k,
                        bucket_size=BUCKET_SIZE,
                        approx_match=APPROX_MATCH,
                        theta=THETA,
                    )
                    
                    pruned_candidates = watermarker.prune_candidates_by_connectivity(
                        attacked_adj_dict,
                        candidates,
                        SWi_edges,
                        max_passes=5,
                    )
                    
                    detection_result = watermarker.detect_watermark_subgraph(
                        attacked_adj_dict,
                        SWi_edges,
                        pruned_candidates,
                        L=L,
                    )
                    
                    success = detection_result is not None
                    iteration_data["success"] = success
                    status = "SUCCESS" if success else "FAILED"
                    cc_str = f"{cc_change:.4f}%" if cc_change != float('inf') else "inf"
                    print(f"    Iteration {iteration + 1}: {status} (ED: {edit_dist:.4f}%, dk-2: {dk2_dev:.6f}, CC: {cc_str})")
                    
                    if success:
                        successes += 1
                except Exception as e:
                    error_msg = str(e)
                    print(f"    Iteration {iteration + 1}: ERROR - {error_msg}")
                    iteration_data["error"] = error_msg
                    edit_distances.append(0.0)
                    dk2_deviations.append(0.0)
                    clustering_changes.append(0.0)
                    execution_times.append(0.0)
                    iteration_data["total_execution_time"] = 0.0
                
                flip_pct = (num_flips / watermarked_num_edges) * 100
                iteration_data["flip_percentage"] = flip_pct
                iterations_data.append(iteration_data)
            
            # Calculate statistics and store results (same as before)
            success_rate = (successes / 10) * 100
            flip_pct = (num_flips / watermarked_num_edges) * 100
            avg_edit_distance = sum(edit_distances) / len(edit_distances) if edit_distances else 0.0
            min_edit_distance = min(edit_distances) if edit_distances else 0.0
            max_edit_distance = max(edit_distances) if edit_distances else 0.0
            avg_dk2_deviation = sum(dk2_deviations) / len(dk2_deviations) if dk2_deviations else 0.0
            min_dk2_deviation = min(dk2_deviations) if dk2_deviations else 0.0
            max_dk2_deviation = max(dk2_deviations) if dk2_deviations else 0.0
            
            finite_clustering_changes = [cc for cc in clustering_changes if cc != float('inf')]
            if finite_clustering_changes:
                avg_clustering_change = sum(finite_clustering_changes) / len(finite_clustering_changes)
                min_clustering_change = min(finite_clustering_changes)
                max_clustering_change = max(finite_clustering_changes)
                has_inf = any(cc == float('inf') for cc in clustering_changes)
            else:
                avg_clustering_change = 0.0
                min_clustering_change = 0.0
                max_clustering_change = 0.0
                has_inf = any(cc == float('inf') for cc in clustering_changes)
            
            avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0.0
            min_execution_time = min(execution_times) if execution_times else 0.0
            max_execution_time = max(execution_times) if execution_times else 0.0
            total_attack_time = sum(execution_times) if execution_times else 0.0
            
            total_execution_times = [iter_data["total_execution_time"] for iter_data in iterations_data]
            avg_total_execution_time = sum(total_execution_times) / len(total_execution_times) if total_execution_times else 0.0
            min_total_execution_time = min(total_execution_times) if total_execution_times else 0.0
            max_total_execution_time = max(total_execution_times) if total_execution_times else 0.0
            total_execution_time = sum(total_execution_times) if total_execution_times else 0.0
            
            results["none"]["random"].append({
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
                "avg_clustering_change": avg_clustering_change,
                "min_clustering_change": min_clustering_change,
                "max_clustering_change": max_clustering_change,
                "has_inf_clustering": has_inf,
                "clustering_time": 0.0,
                "avg_execution_time": avg_execution_time,
                "min_execution_time": min_execution_time,
                "max_execution_time": max_execution_time,
                "total_attack_time": total_attack_time,
                "avg_total_execution_time": avg_total_execution_time,
                "min_total_execution_time": min_total_execution_time,
                "max_total_execution_time": max_total_execution_time,
                "total_execution_time": total_execution_time,
                "iterations": iterations_data
            })
            
            print(f"    Success rate: {success_rate:.1f}% ({successes}/10)")
            print(f"    Edit distance: avg={avg_edit_distance:.4f}%, min={min_edit_distance:.4f}%, max={max_edit_distance:.4f}%")
            print(f"    dk-2 deviation: avg={avg_dk2_deviation:.6f}, min={min_dk2_deviation:.6f}, max={max_dk2_deviation:.6f}")
            cc_summary = f"avg={avg_clustering_change:.4f}%, min={min_clustering_change:.4f}%, max={max_clustering_change:.4f}%"
            if has_inf:
                cc_summary += " (some inf)"
            print(f"    Clustering coeff change: {cc_summary}")
            print(f"    Execution time: avg={avg_execution_time:.4f}s, min={min_execution_time:.4f}s, max={max_execution_time:.4f}s, total={total_attack_time:.4f}s")
            print()
            
            num_flips += flip_increment
    
    # Now test cluster-based attacks for each clustering method
    for clustering_method in CLUSTERING_METHODS:
        print("=" * 72)
        print(f"CLUSTER-BASED ATTACKS (Clustering method: {clustering_method})")
        print("=" * 72)
        print()
        
        # Perform clustering for this method
        print(f"Performing graph clustering using {clustering_method}...")
        clusterer = GraphClusterer(random_seed=RNG_SEED)
        clustering_result = None
        clustering_map = None
        clustering_time = 0.0
        try:
            clustering_result = clusterer.cluster_graph(watermarked_adj_dict, clustering_method)
            clustering_map = clustering_result.clustering_map
            clustering_time = clustering_result.execution_time
            print(f"  Clustering successful: {clustering_result.num_clusters} clusters found")
            print(f"  Clustering time: {clustering_time:.4f}s")
            # Store clustering info for JSON output
            clustering_info[clustering_method] = {
                "performed": True,
                "num_clusters": clustering_result.num_clusters,
                "clustering_time": clustering_time
            }
        except Exception as e:
            print(f"  Clustering failed: {e}")
            print(f"  Skipping cluster-based attacks for {clustering_method}")
            results[clustering_method] = {
                "random": [],
                "intra_add_inter_remove": [],
                "intra_remove_inter_add": []
            }
            # Store clustering info for JSON output (failed)
            clustering_info[clustering_method] = {
                "performed": False,
                "num_clusters": None,
                "clustering_time": None,
                "error": str(e)
            }
            continue
        print()
        
        # Initialize results for this clustering method
        results[clustering_method] = {
            "random": [],
            "intra_add_inter_remove": [],
            "intra_remove_inter_add": []
        }
        
        if max_flips == 0:
            print("  Warning: 0.1% of edges is 0, skipping attack tests")
        else:
            num_flips = min(1, max_flips)
            
            while num_flips <= max_flips:
                print(f"Flip level: {num_flips} edges")
                print("-" * 72)
                
                # Test cluster-based attack types
                for attack_type in ["intra_add_inter_remove", "intra_remove_inter_add"]:
                    print(f"  {attack_type.replace('_', ' ').title()}:")
                    successes = 0
                    edit_distances = []
                    dk2_deviations = []
                    clustering_changes = []
                    execution_times = []
                    iterations_data = []  # Store per-iteration data
                    
                    # Determine clustering time for this attack type
                    attack_clustering_time = clustering_time
                
                    for iteration in range(10):
                        # Apply attack
                        iteration_data = {
                            "iteration": iteration + 1,
                            "num_flips": num_flips,
                            "flip_percentage": 0.0,  # Will be calculated after
                            "success": False,
                            "edit_distance": 0.0,
                            "dk2_deviation": 0.0,
                            "clustering_coefficient_change": 0.0,
                            "execution_time": 0.0,
                            "clustering_time": attack_clustering_time,
                            "total_execution_time": 0.0,  # attack_time + clustering_time
                            "error": None
                        }
                        
                        try:
                            if attack_type == "intra_add_inter_remove":
                                attack_result = attacker.intra_add_inter_remove_attack(
                                    watermarked_adj_dict, clustering_map, num_flips
                                )
                            elif attack_type == "intra_remove_inter_add":
                                attack_result = attacker.intra_remove_inter_add_attack(
                                    watermarked_adj_dict, clustering_map, num_flips
                                )
                            else:
                                continue
                        
                            attacked_adj_dict = attack_result.attacked_graph
                            
                            # Track execution time (attack time only)
                            exec_time = attack_result.execution_time
                            execution_times.append(exec_time)
                            iteration_data["execution_time"] = exec_time
                            
                            # Total execution time includes clustering time for cluster-based attacks
                            total_exec_time = exec_time + attack_clustering_time
                            iteration_data["total_execution_time"] = total_exec_time
                            
                            # Calculate edit distance
                            edit_dist = calculate_edit_distance(watermarked_adj_dict, attacked_adj_dict)
                            edit_distances.append(edit_dist)
                            iteration_data["edit_distance"] = edit_dist
                            
                            # Calculate dk-2 deviation
                            dk2_dev = calculate_dk2_deviation(watermarked_adj_dict, attacked_adj_dict)
                            dk2_deviations.append(dk2_dev)
                            iteration_data["dk2_deviation"] = dk2_dev
                            
                            # Calculate clustering coefficient change
                            cc_change = calculate_clustering_coefficient_change(watermarked_adj_dict, attacked_adj_dict)
                            clustering_changes.append(cc_change)
                            # Handle infinity for JSON (convert to string or null)
                            if cc_change == float('inf'):
                                iteration_data["clustering_coefficient_change"] = "inf"
                            else:
                                iteration_data["clustering_coefficient_change"] = cc_change
                            
                            # Try detection
                            # Reconstruct clean view (same as before)
                            Wi_clean, placement_clean, SWi_edges, labels_clean = watermarker.reconstruct_clean_view(
                                host_adj_dict, seed, k=Wi.k, p=P, delta=DELTA, bucket_size=BUCKET_SIZE
                            )
                            
                            # Build candidate lists on attacked graph
                            candidates = watermarker.build_candidate_lists(
                                attacked_adj_dict,
                                labels_clean,
                                k=Wi.k,
                                bucket_size=BUCKET_SIZE,
                                approx_match=APPROX_MATCH,
                                theta=THETA,
                            )
                            
                            # Prune candidates
                            pruned_candidates = watermarker.prune_candidates_by_connectivity(
                                attacked_adj_dict,
                                candidates,
                                SWi_edges,
                                max_passes=5,
                            )
                            
                            # Detect watermark
                            detection_result = watermarker.detect_watermark_subgraph(
                                attacked_adj_dict,
                                SWi_edges,
                                pruned_candidates,
                                L=L,
                            )
                            
                            success = detection_result is not None
                            iteration_data["success"] = success
                            status = "SUCCESS" if success else "FAILED"
                            # Format clustering change (handle infinity case)
                            cc_str = f"{cc_change:.4f}%" if cc_change != float('inf') else "inf"
                            print(f"    Iteration {iteration + 1}: {status} (ED: {edit_dist:.4f}%, dk-2: {dk2_dev:.6f}, CC: {cc_str})")
                            
                            if success:
                                successes += 1
                        except Exception as e:
                            error_msg = str(e)
                            print(f"    Iteration {iteration + 1}: ERROR - {error_msg}")
                            iteration_data["error"] = error_msg
                            edit_distances.append(0.0)  # Default value on error
                            dk2_deviations.append(0.0)  # Default value on error
                            clustering_changes.append(0.0)  # Default value on error
                            execution_times.append(0.0)  # Default value on error
                            iteration_data["total_execution_time"] = attack_clustering_time  # Only clustering time on error
                        
                        # Calculate flip percentage
                        flip_pct = (num_flips / watermarked_num_edges) * 100
                        iteration_data["flip_percentage"] = flip_pct
                        iterations_data.append(iteration_data)
                    
                    success_rate = (successes / 10) * 100
                    flip_pct = (num_flips / watermarked_num_edges) * 100
                    avg_edit_distance = sum(edit_distances) / len(edit_distances) if edit_distances else 0.0
                    min_edit_distance = min(edit_distances) if edit_distances else 0.0
                    max_edit_distance = max(edit_distances) if edit_distances else 0.0
                    avg_dk2_deviation = sum(dk2_deviations) / len(dk2_deviations) if dk2_deviations else 0.0
                    min_dk2_deviation = min(dk2_deviations) if dk2_deviations else 0.0
                    max_dk2_deviation = max(dk2_deviations) if dk2_deviations else 0.0
                    
                    # Calculate clustering coefficient change statistics (handle infinity)
                    finite_clustering_changes = [cc for cc in clustering_changes if cc != float('inf')]
                    if finite_clustering_changes:
                        avg_clustering_change = sum(finite_clustering_changes) / len(finite_clustering_changes)
                        min_clustering_change = min(finite_clustering_changes)
                        max_clustering_change = max(finite_clustering_changes)
                        has_inf = any(cc == float('inf') for cc in clustering_changes)
                    else:
                        avg_clustering_change = 0.0
                        min_clustering_change = 0.0
                        max_clustering_change = 0.0
                        has_inf = any(cc == float('inf') for cc in clustering_changes)
                    
                    # Calculate execution time statistics (attack time only)
                    avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0.0
                    min_execution_time = min(execution_times) if execution_times else 0.0
                    max_execution_time = max(execution_times) if execution_times else 0.0
                    total_attack_time = sum(execution_times) if execution_times else 0.0
                    
                    # Calculate total execution time statistics (including clustering time)
                    total_execution_times = [iter_data["total_execution_time"] for iter_data in iterations_data]
                    avg_total_execution_time = sum(total_execution_times) / len(total_execution_times) if total_execution_times else 0.0
                    min_total_execution_time = min(total_execution_times) if total_execution_times else 0.0
                    max_total_execution_time = max(total_execution_times) if total_execution_times else 0.0
                    total_execution_time = sum(total_execution_times) if total_execution_times else 0.0
                    
                    results[clustering_method][attack_type].append({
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
                        "avg_clustering_change": avg_clustering_change,
                        "min_clustering_change": min_clustering_change,
                        "max_clustering_change": max_clustering_change,
                        "has_inf_clustering": has_inf,
                        "clustering_time": attack_clustering_time,
                        "avg_execution_time": avg_execution_time,
                        "min_execution_time": min_execution_time,
                        "max_execution_time": max_execution_time,
                        "total_attack_time": total_attack_time,
                        "avg_total_execution_time": avg_total_execution_time,
                        "min_total_execution_time": min_total_execution_time,
                        "max_total_execution_time": max_total_execution_time,
                        "total_execution_time": total_execution_time,
                        "iterations": iterations_data  # Per-iteration data with all metrics
                    })
                    
                    print(f"    Success rate: {success_rate:.1f}% ({successes}/10)")
                    print(f"    Edit distance: avg={avg_edit_distance:.4f}%, min={min_edit_distance:.4f}%, max={max_edit_distance:.4f}%")
                    print(f"    dk-2 deviation: avg={avg_dk2_deviation:.6f}, min={min_dk2_deviation:.6f}, max={max_dk2_deviation:.6f}")
                    cc_summary = f"avg={avg_clustering_change:.4f}%, min={min_clustering_change:.4f}%, max={max_clustering_change:.4f}%"
                    if has_inf:
                        cc_summary += " (some inf)"
                    print(f"    Clustering coeff change: {cc_summary}")
                    if attack_clustering_time > 0:
                        print(f"    Execution time (attack only): avg={avg_execution_time:.4f}s, min={min_execution_time:.4f}s, max={max_execution_time:.4f}s, total={total_attack_time:.4f}s")
                        print(f"    Execution time (total, incl. clustering): avg={avg_total_execution_time:.4f}s, min={min_total_execution_time:.4f}s, max={max_total_execution_time:.4f}s, total={total_execution_time:.4f}s (clustering: {attack_clustering_time:.4f}s)")
                    else:
                        print(f"    Execution time: avg={avg_execution_time:.4f}s, min={min_execution_time:.4f}s, max={max_execution_time:.4f}s, total={total_attack_time:.4f}s")
                    print()
                
                num_flips += flip_increment
    
    print()
    print("Summary:")
    print("=" * 72)
    
    # Print summary organized by clustering method
    # First, random attack (no clustering)
    if "none" in results and results["none"]["random"]:
        print("Random Attack (No clustering):")
        print("-" * 72)
        for result in results["none"]["random"]:
            cc_str = f"{result['avg_clustering_change']:.4f}%"
            if result.get('has_inf_clustering', False):
                cc_str += " (some inf)"
            time_str = f"Time: avg={result['avg_execution_time']:.4f}s"
            print(f"  {result['num_flips']:4d} edges ({result['flip_percentage']:6.4f}%): "
                  f"{result['success_rate']:5.1f}% success rate, "
                  f"ED: avg={result['avg_edit_distance']:.4f}%, "
                  f"dk-2: avg={result['avg_dk2_deviation']:.6f}, "
                  f"CC: {cc_str}, "
                  f"{time_str}")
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
                if result.get('has_inf_clustering', False):
                    cc_str += " (some inf)"
                time_str = f"Time: avg={result['avg_total_execution_time']:.4f}s" if result.get('clustering_time', 0) > 0 else f"Time: avg={result['avg_execution_time']:.4f}s"
                print(f"  {result['num_flips']:4d} edges ({result['flip_percentage']:6.4f}%): "
                      f"{result['success_rate']:5.1f}% success rate, "
                      f"ED: avg={result['avg_edit_distance']:.4f}%, "
                      f"dk-2: avg={result['avg_dk2_deviation']:.6f}, "
                      f"CC: {cc_str}, "
                      f"{time_str}")
            print()

    # Prepare results for JSON output
    # clustering_info was already populated during the loop
    # Add entries for methods that weren't tested (shouldn't happen, but be safe)
    for clustering_method in CLUSTERING_METHODS:
        if clustering_method not in clustering_info:
            clustering_info[clustering_method] = {
                "performed": False,
                "num_clusters": None,
                "clustering_time": None
            }
    
    output_data = {
        "configuration": {
            "graph_file": str(graph_path),
            "p": P,
            "delta": DELTA,
            "k": Wi.k,
            "bucket_size": BUCKET_SIZE,
            "approx_match": APPROX_MATCH,
            "theta": THETA,
            "L": L,
            "clustering_methods": CLUSTERING_METHODS,
            "iterations_per_flip_level": 10,
            "flip_increment": flip_increment,
            "max_flips": max_flips
        },
        "graph_statistics": {
            "num_nodes": n_nodes,
            "num_edges": num_edges,
            "watermarked_num_edges": watermarked_num_edges
        },
        "clustering": clustering_info,
        "initial_extraction": {
            "success": success,
            "detection_result": detection_result if detection_result else None
        },
        "attack_results": results
    }
    
    # Save to JSON file
    output_file = graph_path.stem + "_attack_results_tolerance.json"
    output_path = graph_path.parent / output_file
    
    # Convert data to JSON-serializable format (handle infinity, sets, etc.)
    def make_json_serializable(obj):
        """Recursively convert objects to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_json_serializable(item) for item in obj]
        elif isinstance(obj, float):
            if obj == float('inf'):
                return "inf"
            elif obj == float('-inf'):
                return "-inf"
            elif math.isnan(obj):
                return "nan"
            return obj
        elif isinstance(obj, (int, str, bool)) or obj is None:
            return obj
        else:
            return str(obj)
    
    json_data = make_json_serializable(output_data)
    
    with open(output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    print(f"Results saved to: {output_path}")
    print()

    return {
        "host_graph": host_graph,
        "host_adjacency": host_adj_dict,
        "watermarker": watermarker,
        "seed": seed,
        "watermark_graph": Wi,
        "placement": placement,
        "embed_result": embed_result,
        "watermarked_adjacency": watermarked_adj_dict,
        "initial_extraction": {
            "success": success,
            "detection_result": detection_result,
        },
        "attack_results": results,
        "clustering_result": clustering_result if clustering_map is not None else None,
        "json_output_file": str(output_path),
    }


if __name__ == "__main__":
    run_pipeline()
