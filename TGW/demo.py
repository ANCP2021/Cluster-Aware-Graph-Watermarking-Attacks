"""
Graph Watermarking Demo

This demo simulates a real-world scenario where a data provider (e.g., social network,
research institution, or data marketplace) wants to watermark their graph data before
distributing it to users. The watermarking process ensures that if the data is
misused or redistributed without permission, the provider can prove ownership.

Scenario:
- Data Provider: A social network company with user relationship data
- User: A researcher requesting access to the data for academic purposes
- Goal: Embed a unique watermark that identifies the specific user and timestamp

The demo walks through all 4 steps of the watermarking algorithm from the paper:
1. Generate Omega_i: Derive seed from user signature and provider's secret key
2. Generate Watermark Graph Wi: Create unique Erdos-Renyi graph
3. Select Watermark Placement: Use NSDhash to select nodes deterministically
4. Embed Watermark: XOR watermark into host graph and anonymize
"""

import os
import time
import random
from typing import Dict, Set, Tuple, Union
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from TGW import GraphWatermarker, Node, Adjacency

def create_realistic_social_graph(n_nodes: int, avg_degree: int = 15) -> Adjacency:
    """
    Create a realistic social network graph using a scale-free model.
    
    This simulates a real social network where some users have many connections
    (influencers) while most users have fewer connections.
    
    Args:
        n_nodes: Number of users in the social network
        avg_degree: Target average degree per node
        
    Returns:
        Adjacency list representation of the social network
    """
    print(f"    Creating social network with {n_nodes} users (target avg degree: {avg_degree})")
    
    # Initialize adjacency list
    adj: Adjacency = {i: set() for i in range(n_nodes)}
    
    # Create a scale-free network using preferential attachment
    # Start with a small clique
    initial_size = min(5, n_nodes)
    for i in range(initial_size):
        for j in range(i + 1, initial_size):
            adj[i].add(j)
            adj[j].add(i)
    
    # Add remaining nodes with preferential attachment
    for new_node in range(initial_size, n_nodes):
        # Calculate connection probabilities based on existing degrees
        degrees = [len(adj[i]) for i in range(new_node)]
        total_degree = sum(degrees)
        
        if total_degree > 0:
            # Connect to existing nodes with probability proportional to their degree
            for existing_node in range(new_node):
                if random.random() < (degrees[existing_node] / total_degree) * (avg_degree / n_nodes):
                    adj[new_node].add(existing_node)
                    adj[existing_node].add(new_node)
    
    # Add some random connections to increase connectivity
    for _ in range(n_nodes * 2):
        u, v = random.sample(range(n_nodes), 2)
        if v not in adj[u]:
            adj[u].add(v)
            adj[v].add(u)
    
    actual_avg_degree = sum(len(neighbors) for neighbors in adj.values()) / n_nodes
    print(f"    Created graph with {n_nodes} nodes, {sum(len(neighbors) for neighbors in adj.values())//2} edges")
    print(f"    Actual average degree: {actual_avg_degree:.1f}")
    
    return adj

def main():
    print("=" * 80)
    print("Towards Graph Watermarking Demo")
    print("=" * 80)
    print()
    
    print("SCENARIO SETUP")
    print("-" * 40)
    print("Data Provider: SocialNetwork Inc. (owns user relationship data)")
    print("User: Dr. Alice Researcher (requesting data for academic research)")
    print("Purpose: Embed watermark to track data usage and prevent unauthorized redistribution")
    print()
    
    # Data Provider Setup
    print("1. DATA PROVIDER SETUP")
    print("   - Generating secret graph key K_G (32 random bytes)")
    K_G = os.urandom(32)  # Data provider's secret key - NEVER shared with users
    watermarker = GraphWatermarker(graph_key=K_G)
    print(f"   - Graph key K_G: {K_G.hex()[:16]}... (first 16 bytes)")
    print("   - GraphWatermarker initialized with secret key")
    print()
    
    # User Setup
    print("2. USER SETUP")
    print("   - Dr. Alice generates her RSA keypair for authentication")
    user_private_key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    user_public_key = user_private_key.public_key()
    user_public_pem = user_public_key.public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo
    )
    print("   - RSA-3072 keypair generated")
    print("   - Public key will be shared with data provider")
    print("   - Private key remains secret with Dr. Alice")
    print()
    
    # Create Host Graph (Social Network Data)
    # This can be replaced with any other graph
    print("3. HOST GRAPH CREATION")
    print("   - Creating realistic social network graph (user relationships)")
    n_nodes = 10000  # 10K users in the social network
    host_graph = create_realistic_social_graph(n_nodes, avg_degree=20)
    print(f"   - Host graph G: {n_nodes} nodes, {sum(len(neighbors) for neighbors in host_graph.values())//2} edges")
    print()
    
    print("STEP 1: GENERATE OMEGA_I (SEED GENERATION)")
    print("-" * 50)
    print("Purpose: Derive a deterministic seed from user signature and provider's secret key")
    print("Security: Only the legitimate user can generate the correct seed")
    print()
    
    # Data Provider sends timestamp to user
    print("1a. Data Provider sends timestamp T to Dr. Alice")
    T = int(time.time())  # Current UNIX timestamp
    print(f"   - Timestamp T: {T} ({time.ctime(T)})")
    print("   - This timestamp will be used to create a unique watermark")
    print()
    
    # User signs the timestamp
    print("1b. Dr. Alice signs timestamp T with her private key")
    signature = user_private_key.sign(
        str(T).encode("utf-8"),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
        hashes.SHA256(),
    )
    print(f"   - Signature K_i^priv(T): {signature.hex()[:32]}... (first 32 bytes)")
    print("   - This proves Dr. Alice's identity and timestamp authenticity")
    print()
    
    # Data Provider verifies signature and derives seed
    print("1c. Data Provider verifies signature and derives Omega_i")
    seed = watermarker.generate_seed(
        user_public_key_pem=user_public_pem,
        signed_timestamp=signature,
        timestamp=T,
        sig_scheme="RSA-PSS-SHA256",
    )
    print(f"   - Omega_i (hex): {seed.omega_bytes.hex()}")
    print(f"   - Omega_i (int): {seed.omega_int}")
    print("   - This seed is unique to Dr. Alice and this timestamp")
    print("   - Same inputs will always produce the same seed (deterministic)")
    print()
    
    print("STEP 2: GENERATE WATERMARK GRAPH W_i")
    print("-" * 50)
    print("Purpose: Create a unique Erdos-Renyi graph that serves as the watermark")
    print("Uniqueness: The graph structure is unique to the user and timestamp")
    print()
    
    print("2a. Computing watermark graph parameters")
    p = 0.5  # Edge probability for Erdős-Rényi graph
    delta = 0.3  # Security parameter for uniqueness bounds
    print(f"   - Edge probability p: {p}")
    print(f"   - Security parameter delta: {delta}")
    print(f"   - Host graph size n: {n_nodes}")
    
    # Compute required k for uniqueness
    import math
    k_required = math.ceil((2.0 + delta) * (math.log(n_nodes, 2)))
    print(f"   - Required k for uniqueness: {k_required} (from formula: k >= (2+delta) * log_2(n))")
    print()
    
    print("2b. Generating watermark graph W_i")
    Wi = watermarker.generate_watermark_graph(n=n_nodes, seed=seed, p=p, delta=delta)
    print(f"   - Watermark graph W_i: k={Wi.k} nodes, p={Wi.p}, |E|={len(Wi.edges)} edges")
    print(f"   - Expected edges: {Wi.k * (Wi.k - 1) // 2 * Wi.p:.0f} (theoretical)")
    print(f"   - Actual edges: {len(Wi.edges)} (random realization)")
    
    # Show sample edges
    sample_edges = list(Wi.edges)[:10]
    print(f"   - Sample edges (indices 0..{Wi.k-1}): {sample_edges}")
    print("   - This graph structure is unique to Dr. Alice and this timestamp")
    print()
    
    print("STEP 3: SELECT WATERMARK PLACEMENT")
    print("-" * 50)
    print("Purpose: Use NSDhash to deterministically select k nodes from host graph")
    print("Robustness: NSDhash provides resistance to local graph modifications")
    print()
    
    print("3a. Computing NSDhash for all nodes in host graph")
    print("   - NSDhash = SHA-1(neighbor_degrees_sorted)")
    print("   - For each node, get its neighbors' degrees, sort them, hash with SHA-1")
    print("   - This creates a robust fingerprint of each node's local structure")
    print()
    
    print("3b. Selecting k nodes using deterministic PRNG")
    placement = watermarker.select_watermark_placement(host_graph, seed, k=Wi.k)
    X = placement.X  # Selected nodes
    S_edges = placement.S_edges  # Induced edges among selected nodes
    
    print(f"   - Selected |X|={len(X)} nodes for watermark placement")
    print(f"   - First 10 selected nodes: {X[:10]}")
    print(f"   - Induced subgraph has |S_edges|={len(S_edges)} edges")
    print(f"   - Sample S_edges (positions 0..{Wi.k-1}): {list(S_edges)[:10]}")
    print("   - Selection is deterministic: same graph + seed = same nodes")
    print()
    
    print("STEP 4: EMBED WATERMARK")
    print("-" * 50)
    print("Purpose: XOR watermark graph into host graph and optionally anonymize")
    print("Stealth: Watermark is embedded but not easily detectable")
    print()
    
    print("4a. XOR embedding: Toggle edges where watermark graph has edges")
    print("   - For each edge (i,j) in Wi, toggle edge between X[i] and X[j]")
    print("   - If edge exists in host graph -> remove it")
    print("   - If edge doesn't exist -> add it")
    print("   - This creates a unique pattern that can be detected later")
    print()
    
    print("4b. Adding connectivity path (optional)")
    print("   - Add edges (x_i, x_{i+1}) to ensure watermark subgraph is connected")
    print("   - This improves robustness against graph modifications")
    print()
    
    print("4c. Embedding watermark into host graph")
    # Robustness parameters (strict defaults):
    bucket_size = 1        # >1 enables bucketized NSD labels in detection
    approx_match = False   # True enables approximate NSD matching in detection
    theta = 1.0            # Overlap threshold in [0,1]
    m = 1                  # Number of disjoint watermark embeddings (1 = no redundancy)
    L = 0                  # Maximum edge differences allowed (0 = strict, >0 = approximate)

    if m == 1:
        # Single watermark embedding (original behavior)
        embed_result = watermarker.embed_watermark(
            host_graph,
            placement=placement,
            Wi=Wi,
            connect_path=True,      # Add connectivity path
            reassign_ids=True,      # Anonymize by reassigning node IDs
            seed=seed,              # Use same seed for deterministic ID reassignment
        )
        watermarked_graph = embed_result.G_w
        X_old = embed_result.X_old  # Original node IDs
        X_new = embed_result.X_new  # New anonymized node IDs
        id_map = embed_result.id_map  # Mapping from old to new IDs
    else:
        # Multiple watermark embeddings for redundancy
        print(f"   - Embedding {m} disjoint watermarks for redundancy")
        placements = watermarker.select_multiple_watermark_placements(
            host_graph, seed, k=Wi.k, m=m
        )
        multi_embed_result = watermarker.embed_multiple_watermarks(
            host_graph,
            placements=placements,
            Wi=Wi,
            connect_path=True,      # Add connectivity path
            reassign_ids=True,      # Anonymize by reassigning node IDs
            seed=seed,              # Use same seed for deterministic ID reassignment
        )
        watermarked_graph = multi_embed_result.G_w
        X_old = multi_embed_result.placements[0]  # First placement for display
        X_new = multi_embed_result.placements_new[0]  # First placement for display
        id_map = multi_embed_result.id_map  # Mapping from old to new IDs
    
    print(f"   - Watermarked graph G_w: {len(watermarked_graph)} nodes")
    print(f"   - Total edges in G_w: {sum(len(neighbors) for neighbors in watermarked_graph.values())//2}")
    print(f"   - First 10 node mappings (old->new): {list(zip(X_old[:10], X_new[:10]))}")
    print("   - All node IDs have been reassigned for anonymization")
    print()
    
    print("WATERMARKING COMPLETE")
    print("-" * 50)
    print("The social network data has been successfully watermarked!")
    print()
    
    print("SUMMARY:")
    print(f"  Original graph: {n_nodes} nodes, {sum(len(neighbors) for neighbors in host_graph.values())//2} edges")
    print(f"  Watermarked graph: {len(watermarked_graph)} nodes, {sum(len(neighbors) for neighbors in watermarked_graph.values())//2} edges")
    print(f"  Watermark size: {Wi.k} nodes, {len(Wi.edges)} edges")
    print(f"  User: Dr. Alice Researcher")
    print(f"  Timestamp: {T} ({time.ctime(T)})")
    print(f"  Seed: {seed.omega_bytes.hex()[:16]}...")
    print()
    
    print("WATERMARK DETECTION DEMONSTRATION")
    print("-" * 50)
    print("Scenario: Data Provider wants to verify watermark in distributed graph")
    print("Goal: Detect if the watermark is present and identify the user")
    print()
    
    print("DETECTION STEP 1: RECONSTRUCT CLEAN VIEW")
    print("-" * 50)
    print("Purpose: Regenerate watermark from original graph and user signature")
    print("Input: Original graph G, graph key K_G, user signature K_i^priv(T)")
    print("Output: Watermark graph W_i, node placement, clean subgraph S^{W_i}")
    print()
    
    print("1a. Data Provider has access to:")
    print("   - Original graph G (before watermarking)")
    print("   - Secret graph key K_G")
    print("   - Dr. Alice's signature K_i^priv(T)")
    print("   - Embedding parameters (k, p, delta)")
    print()
    
    print("1b. Regenerating Omega_i from user signature and graph key")
    # Note: In practice, this would be done for each suspected user
    detection_seed = watermarker.generate_seed(
        user_public_key_pem=user_public_pem,
        signed_timestamp=signature,
        timestamp=T,
        sig_scheme="RSA-PSS-SHA256",
    )
    print(f"   - Regenerated Omega_i: {detection_seed.omega_bytes.hex()[:16]}...")
    print("   - Same seed as embedding (deterministic)")
    print()
    
    print("1c. Reconstructing clean view from original graph")
    if m == 1:
        # Single watermark detection (original behavior)
        Wi_detected, placement_detected, SWi_edges_detected, labels_clean = watermarker.reconstruct_clean_view(
            G_orig=host_graph,  # Original graph before watermarking
            seed=detection_seed,
            k=Wi.k,           # Same k as embedding
            p=Wi.p,           # Same p as embedding
            delta=0.3,        # Same delta as embedding
            bucket_size=bucket_size,  # Use bucketized labels in clean view (1 = strict)
        )
    else:
        # Multiple watermark detection - use first placement for clean view reconstruction
        # In practice, we might want to try all m placements, but for simplicity use the first
        placements_detected = watermarker.select_multiple_watermark_placements(
            host_graph, detection_seed, k=Wi.k, m=m
        )
        placement_detected = placements_detected[0]  # Use first placement for clean view
        
        # Create clean view using first placement
        G_clean = watermarker.embed_xor_into_subgraph(
            host_graph,
            placement=placement_detected,
            Wi=Wi,
            connect_path=True,
            in_place=False,
        )
        
        # Extract NSD labels and subgraph structure from clean version
        labels_clean: Dict[int, str] = {}
        SWi_edges_detected: Set[Tuple[int, int]] = set()
        X = placement_detected.X
        k_ = Wi.k

        for i in range(k_):
            xi = X[i]
            labels_clean[i] = watermarker._nsd_label(G_clean, xi, bucket_size=bucket_size)
            
            # Extract edges in the modified subgraph S^{W_i}
            nbrs = G_clean.get(xi, set())
            if not nbrs:
                continue
            for j in range(i + 1, k_):
                xj = X[j]
                if xj in nbrs:
                    SWi_edges_detected.add((i, j))
        
        Wi_detected = Wi  # Same watermark graph
    
    print(f"   - Regenerated watermark graph W_i: k={Wi_detected.k}, p={Wi_detected.p}, |E|={len(Wi_detected.edges)}")
    print(f"   - Detected node placement: {len(placement_detected.X)} nodes")
    print(f"   - Clean subgraph S^{{W_i}}: {len(SWi_edges_detected)} edges")
    print(f"   - NSD labels computed for {len(labels_clean)} positions")
    print()
    
    print("1d. Verification of reconstruction")
    print("   - Watermark graph matches embedding: ", Wi_detected.edges == Wi.edges)
    print("   - Node placement matches embedding: ", placement_detected.X == placement.X)
    print("   - Clean subgraph structure: ", len(SWi_edges_detected), "edges")
    print("   - First 10 NSD labels: ", {i: labels_clean[i] for i in list(range(min(Wi_detected.k, 10)))})
    print()
    
    print("DETECTION STEP 2: IDENTIFY CANDIDATE WATERMARK NODES")
    print("-" * 50)
    print("Purpose: Find candidate nodes in target graph G' for each watermark position")
    print("Input: Target graph G', NSD labels from clean version, subgraph structure")
    print("Output: Pruned candidate lists C_i for each position i")
    print()
    
    print("2a. Building initial candidate lists using NSD label matching")
    print("   - Compute NSD labels for all nodes in target graph G'")
    print("   - Group nodes by their NSD labels into buckets")
    print("   - For each watermark position i, find nodes with matching NSD label")
    print()
    
    # Use the watermarked graph as the target graph G'
    target_graph = watermarked_graph
    print(f"   - Target graph G': {len(target_graph)} nodes, {sum(len(neighbors) for neighbors in target_graph.values())//2} edges")
    
    # Step 2a: Build candidate lists
    initial_candidates = watermarker.build_candidate_lists(
        G_prime=target_graph,
        labels_clean=labels_clean,
        k=Wi_detected.k,
        bucket_size=bucket_size,
        approx_match=approx_match,
        theta=theta,
    )
    
    # Show statistics
    total_initial = sum(len(candidates) for candidates in initial_candidates.values())
    avg_initial = total_initial / Wi_detected.k if Wi_detected.k > 0 else 0
    print(f"   - Initial candidate lists: {total_initial} total candidates")
    print(f"   - Average candidates per position: {avg_initial:.1f}")
    print(f"   - First 10 positions: {[len(initial_candidates[i]) for i in range(min(Wi_detected.k, 10))]}")
    print()
    
    print("2b. Pruning candidates using connectivity constraints")
    print("   - Use edge structure from clean subgraph S^{W_i}")
    print("   - Remove candidates that don't maintain required connectivity")
    print("   - Iterate until no more candidates can be pruned")
    print()
    
    # Step 2b: Prune candidates by connectivity
    pruned_candidates = watermarker.prune_candidates_by_connectivity(
        G_prime=target_graph,
        candidates=initial_candidates,
        SWi_edges=SWi_edges_detected,
        max_passes=5
    )
    
    # Show pruning results
    total_pruned = sum(len(candidates) for candidates in pruned_candidates.values())
    avg_pruned = total_pruned / Wi_detected.k if Wi_detected.k > 0 else 0
    reduction = ((total_initial - total_pruned) / total_initial * 100) if total_initial > 0 else 0
    
    print(f"   - Pruned candidate lists: {total_pruned} total candidates")
    print(f"   - Average candidates per position: {avg_pruned:.1f}")
    print(f"   - Reduction: {reduction:.1f}% ({total_initial} -> {total_pruned})")
    print(f"   - First 10 positions: {[len(pruned_candidates[i]) for i in range(min(Wi_detected.k, 10))]}")
    print()
    
    print("2c. Analysis of candidate lists")
    empty_positions = [i for i in range(Wi_detected.k) if len(pruned_candidates[i]) == 0]
    singleton_positions = [i for i in range(Wi_detected.k) if len(pruned_candidates[i]) == 1]
    multiple_positions = [i for i in range(Wi_detected.k) if len(pruned_candidates[i]) > 1]
    
    print(f"   - Empty candidate lists: {len(empty_positions)} positions")
    print(f"   - Singleton candidate lists: {len(singleton_positions)} positions")
    print(f"   - Multiple candidate lists: {len(multiple_positions)} positions")
    
    if empty_positions:
        print(f"   - Empty positions: {empty_positions[:10]}{'...' if len(empty_positions) > 10 else ''}")
    if singleton_positions:
        print(f"   - Singleton positions: {singleton_positions[:10]}{'...' if len(singleton_positions) > 10 else ''}")
    if multiple_positions:
        print(f"   - Multiple positions: {multiple_positions[:10]}{'...' if len(multiple_positions) > 10 else ''}")
    print()

    print("DETECTION STEP 3: RECURSIVE BACKTRACKING TO DETECT S^{W_i}")
    print("-" * 50)
    print("Purpose: Search for watermark subgraph S^{W_i} on target graph G' using strict/approximate matching")
    print("Input: Target graph G', clean subgraph edges S^{W_i}, pruned candidate lists C_i")
    print("Output: Assignment Y = [y_0..y_{k-1}] mapping positions to nodes in G' or None")
    print()

    detection_assignment = watermarker.detect_multiple_watermarks(
        G_prime=target_graph,
        SWi_edges=SWi_edges_detected,
        candidates=pruned_candidates,
        m=m,
        L=L,
    )

    if detection_assignment is None:
        if L == 0:
            print("   - Result: Watermark subgraph NOT found under strict matching.")
        else:
            print(f"   - Result: Watermark subgraph NOT found under approximate matching (L={L}).")
    else:
        if L == 0:
            print("   - Result: Watermark subgraph FOUND under strict matching!")
        else:
            print(f"   - Result: Watermark subgraph FOUND under approximate matching (L={L})!")
        print(f"   - Y (first 10): {detection_assignment[:10]}")
        # Simple sanity: if all lists were singleton, assignment should match those
        all_singleton = all(len(pruned_candidates[i]) == 1 for i in range(Wi_detected.k))
        if all_singleton:
            expected = [next(iter(pruned_candidates[i])) for i in range(Wi_detected.k)]
            print("   - Matches singleton candidates:", detection_assignment == expected)

    print()
    if L == 0:
        print("DETECTION PIPELINE COMPLETE (STRICT MATCHING)")
    else:
        print(f"DETECTION PIPELINE COMPLETE (APPROXIMATE MATCHING, L={L})")
    print()

if __name__ == "__main__":
    main()
