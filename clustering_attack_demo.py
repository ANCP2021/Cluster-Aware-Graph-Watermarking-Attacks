"""
    - clustering_method: Which clustering algorithm to use
    - attack_method: Which attack algorithm to use
    - n_flips: Number of edge flips to perform
    - graph_size: Size of the test graph
"""

import random
import numpy as np
from graph_clustering import GraphClusterer
from graph_attacks import GraphAttacker


def create_test_graph(n_nodes: int, avg_degree: int = 8) -> dict:
    """
    Create a test graph with realistic structure.
    
    Args:
        n_nodes: Number of nodes in the graph
        avg_degree: Target average degree per node
        
    Returns:
        Adjacency list representation of the graph
    """
    print(f"Creating test graph with {n_nodes} nodes (target avg degree: {avg_degree})")
    
    # Initialize adjacency list
    adj = {i: set() for i in range(n_nodes)}
    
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
    for _ in range(n_nodes):
        u, v = random.sample(range(n_nodes), 2)
        if v not in adj[u]:
            adj[u].add(v)
            adj[v].add(u)
    
    actual_avg_degree = sum(len(neighbors) for neighbors in adj.values()) / n_nodes
    num_edges = sum(len(neighbors) for neighbors in adj.values()) // 2
    
    print(f"Created graph: {n_nodes} nodes, {num_edges} edges, avg degree: {actual_avg_degree:.1f}")
    return adj


def main():
    print("=" * 80)
    print("Clustering + Attack Demo")
    print("=" * 80)
    print()
    
    # Clustering method (choose one)
    clustering_method = 'louvain'  # Options: 'greedy_modularity', 'louvain', 'leiden', 'spectral', 'walktrap', 'infomap', 'label_propagation', 'metis', 'random'
    
    # Attack method (choose one)
    attack_method = 'intra_add_inter_remove'  # Options: 'intra_add_inter_remove', 'intra_remove_inter_add', 'random'
    
    # Attack parameters
    n_flips = 20  # Number of edge flips to perform
    
    # Graph parameters
    graph_size = 100  # Number of nodes in the test graph
    
    random_seed = 42
    
    print("CONFIGURATION:")
    print(f"  Clustering method: {clustering_method}")
    print(f"  Attack method: {attack_method}")
    print(f"  Number of flips: {n_flips}")
    print(f"  Graph size: {graph_size} nodes")
    print(f"  Random seed: {random_seed}")
    print()
    
   
    print("STEP 1: Creating Test Graph")
    print("-" * 40)
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    adj = create_test_graph(graph_size)
    print()
    
    print("STEP 2: Applying Clustering")
    print("-" * 40)
    print(f"Clustering method: {clustering_method}")
    
    clusterer = GraphClusterer(random_seed=random_seed)
    
    try:
        clustering_result = clusterer.cluster_graph(adj, clustering_method)
        clustering_map = clustering_result.clustering_map
        
        print(f"  Clustering successful!")
        print(f"  Number of clusters: {clustering_result.num_clusters}")
        print(f"  Execution time: {clustering_result.execution_time:.4f}s")
        print(f"  Parameters used: {clustering_result.parameters}")
        
        # Show cluster size distribution
        cluster_sizes = {}
        for node, cluster in clustering_map.items():
            cluster_sizes[cluster] = cluster_sizes.get(cluster, 0) + 1
        
        print(f"  Cluster sizes: {sorted(cluster_sizes.values())}")
        print()
        
    except Exception as e:
        print(f"  Clustering failed: {e}")
        return
    
    print("STEP 3: Applying Attack")
    print("-" * 40)
    print(f"Attack method: {attack_method}")
    print(f"Number of flips: {n_flips}")
    
    attacker = GraphAttacker(random_seed=random_seed)
    
    try:
        if attack_method == 'intra_add_inter_remove':
            attack_result = attacker.intra_add_inter_remove_attack(adj, clustering_map, n_flips)
        elif attack_method == 'intra_remove_inter_add':
            attack_result = attacker.intra_remove_inter_add_attack(adj, clustering_map, n_flips)
        elif attack_method == 'random':
            attack_result = attacker.random_attack(adj, n_flips)
        else:
            print(f"  Unknown attack method: {attack_method}")
            return
        
        print(f"  Attack successful!")
        print(f"  Actual flips made: {attack_result.flips_made}")
        print(f"  Intra-adds: {attack_result.intra_adds}")
        print(f"  Intra-removes: {attack_result.intra_removes}")
        print(f"  Inter-adds: {attack_result.inter_adds}")
        print(f"  Inter-removes: {attack_result.inter_removes}")
        print(f"  Execution time: {attack_result.execution_time:.4f}s")
        print()
        
    except Exception as e:
        print(f"  Attack failed: {e}")
        return
    
    print("STEP 4: Analysis and Results")
    print("-" * 40)
    
    # Get graph statistics
    original_stats = attacker.get_graph_stats(adj)
    attacked_stats = attacker.get_graph_stats(attack_result.attacked_graph)
    
    print("Graph Statistics:")
    print(f"  Original graph: {original_stats['num_nodes']} nodes, {original_stats['num_edges']} edges")
    print(f"  Attacked graph: {attacked_stats['num_nodes']} nodes, {attacked_stats['num_edges']} edges")
    print(f"  Edge change: {attacked_stats['num_edges'] - original_stats['num_edges']:+d} edges")
    print(f"  Average degree change: {attacked_stats['avg_degree'] - original_stats['avg_degree']:+.2f}")
    print()
    
    print("Attack Effectiveness:")
    print(f"  Target flips: {n_flips}")
    print(f"  Actual flips: {attack_result.flips_made}")
    print(f"  Success rate: {attack_result.flips_made / n_flips * 100:.1f}%")
    print()
    
    print("SUMMARY")
    print("-" * 40)
    print(f"  Successfully applied {clustering_method} clustering")
    print(f"  Successfully applied {attack_method} attack")
    print(f"  Modified {attack_result.flips_made} edges out of {n_flips} attempted")
    print(f"  Total execution time: {clustering_result.execution_time + attack_result.execution_time:.4f}s")
    print()
    
    print("Demo complete!")


if __name__ == "__main__":
    main()
