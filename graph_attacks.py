"""
Graph Watermarking Attack Implementation

This module implements three attack algorithms designed to perturb graph structure
and test the robustness of graph watermarking schemes.

Attack Algorithms:
1. Intra-Add/Inter-Remove Attack: Adds edges within clusters, removes edges between clusters
2. Intra-Remove/Inter-Add Attack: Removes edges within clusters, adds edges between clusters
3. Random Attack: Performs purely random edge flips without considering clustering structure

The first two attacks are cluster-based and strategically target community structure,
while the third serves as a baseline random attack for comparison.
"""

import random
import numpy as np
from typing import Dict, Set, Tuple, List, Union, Optional
from dataclasses import dataclass
import time


@dataclass
class AttackResult:
    """Result of an attack on a graph."""
    attacked_graph: Dict[int, Set[int]]  # Adjacency list of attacked graph
    flips_made: int                      # Actual number of flips performed
    intra_adds: int                       # Number of intra-cluster edge additions
    intra_removes: int                    # Number of intra-cluster edge removals
    inter_adds: int                       # Number of inter-cluster edge additions
    inter_removes: int                    # Number of inter-cluster edge removals
    execution_time: float                 # Time taken to execute attack


class GraphAttacker:
    """
    Implements attack algorithms on graph watermarking schemes.
    
    The attacker uses graph clustering to identify community structure,
    then perturbs edges within and between clusters to potentially
    disrupt watermark detection while maintaining graph properties.
    """
    
    def __init__(self, random_seed: Optional[int] = None):
        """
        Initialize the graph attacker.
        
        Args:
            random_seed: Optional seed for reproducible attacks
        """
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def _copy_adjacency(self, adj: Dict[int, Set[int]]) -> Dict[int, Set[int]]:
        """Create a deep copy of adjacency list."""
        return {node: set(neighbors) for node, neighbors in adj.items()}
    
    def _get_all_nodes(self, adj: Dict[int, Set[int]]) -> Set[int]:
        """Get all nodes from adjacency list."""
        nodes = set(adj.keys())
        for neighbors in adj.values():
            nodes.update(neighbors)
        return nodes
    
    def _validate_inputs(self, adj: Dict[int, Set[int]], clustering_map: Dict[int, int], n: int) -> None:
        """Validate input parameters."""
        if n <= 0:
            raise ValueError("Number of flips n must be positive")
        
        if not adj:
            raise ValueError("Graph cannot be empty")
        
        if not clustering_map:
            raise ValueError("Clustering map cannot be empty")
        
        # Check that all nodes in graph have cluster assignments
        graph_nodes = self._get_all_nodes(adj)
        cluster_nodes = set(clustering_map.keys())
        if not graph_nodes.issubset(cluster_nodes):
            missing = graph_nodes - cluster_nodes
            raise ValueError(f"Nodes {missing} in graph but not in clustering map")
    
    def intra_add_inter_remove_attack(
        self, 
        adj: Dict[int, Set[int]], 
        clustering_map: Dict[int, int], 
        n: int
    ) -> AttackResult:
        """
        Algorithm 1: Intra-Add/Inter-Remove Attack
        
        This attack adds edges within clusters and removes edges between clusters.
        The goal is to strengthen intra-cluster connectivity while weakening
        inter-cluster connectivity.
        
        Args:
            adj: Adjacency list representation of the graph
            clustering_map: Dictionary mapping node_id -> cluster_id
            n: Number of edge flips to perform
            
        Returns:
            AttackResult containing the attacked graph and statistics
        """
        start_time = time.time()
        
        # Validate inputs
        self._validate_inputs(adj, clustering_map, n)
        
        # Get all nodes and create node-to-index mapping
        all_nodes = sorted(list(self._get_all_nodes(adj)))
        num_nodes = len(all_nodes)
        node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
        idx_to_node = {idx: node for node, idx in node_to_idx.items()}
        
        # Convert adjacency list to adjacency matrix
        adj_matrix = np.zeros((num_nodes, num_nodes), dtype=bool)
        for u, neighbors in adj.items():
            u_idx = node_to_idx[u]
            for v in neighbors:
                v_idx = node_to_idx[v]
                adj_matrix[u_idx, v_idx] = True
        
        F = 0
        intra_adds = 0
        inter_removes = 0
        
        # Create reverse clustering map (cluster_id -> set of node indices)
        cluster_to_node_indices: Dict[int, List[int]] = {}
        for node, cluster in clustering_map.items():
            if node in node_to_idx:
                node_idx = node_to_idx[node]
                cluster_to_node_indices.setdefault(cluster, []).append(node_idx)
        
        # Get all clusters
        clusters = list(cluster_to_node_indices.keys())
        
        # Pre-compute and maintain candidate sets for efficiency (using indices)
        # Intra-add candidates: (cluster_id -> list of (u_idx, v_idx) pairs that can be added)
        intra_add_candidates: Dict[int, List[Tuple[int, int]]] = {}
        for cluster_id, node_indices in cluster_to_node_indices.items():
            candidates = []
            for i, u_idx in enumerate(node_indices):
                for j in range(i + 1, len(node_indices)):
                    v_idx = node_indices[j]
                    if not adj_matrix[u_idx, v_idx]:
                        candidates.append((u_idx, v_idx))
            if candidates:
                intra_add_candidates[cluster_id] = candidates
        
        # Pre-compute inter-remove candidates: edges between different clusters (using indices)
        inter_remove_candidates: List[Tuple[int, int]] = []
        for u_idx in range(num_nodes):
            u = idx_to_node[u_idx]
            u_cluster = clustering_map.get(u)
            if u_cluster is None:
                continue
            for v_idx in range(u_idx + 1, num_nodes):
                if adj_matrix[u_idx, v_idx]:
                    v = idx_to_node[v_idx]
                    v_cluster = clustering_map.get(v)
                    if v_cluster is not None and u_cluster != v_cluster:
                        inter_remove_candidates.append((u_idx, v_idx))
        
        while F < n:
            # Sample alpha ~ U(0,1)
            alpha = random.random()
            
            if alpha < 0.5:
                # Intra-add: Add edge within a cluster
                if not intra_add_candidates:
                    break
                    
                # Select random cluster that has candidates
                cluster = random.choice(list(intra_add_candidates.keys()))
                candidates = intra_add_candidates[cluster]
                
                if candidates:
                    # Randomly select and remove from candidates
                    idx = random.randrange(len(candidates))
                    u_idx, v_idx = candidates.pop(idx)
                    
                    # If no more candidates for this cluster, remove it
                    if not candidates:
                        del intra_add_candidates[cluster]
                    
                    # Add edge using matrix operations
                    adj_matrix[u_idx, v_idx] = True
                    adj_matrix[v_idx, u_idx] = True
                    
                    F += 1
                    intra_adds += 1
            
            else:
                # Inter-remove: Remove edge between clusters
                if not inter_remove_candidates:
                    break
                
                # Randomly select and remove from candidates
                idx = random.randrange(len(inter_remove_candidates))
                u_idx, v_idx = inter_remove_candidates.pop(idx)
                
                # Remove edge using matrix operations
                adj_matrix[u_idx, v_idx] = False
                adj_matrix[v_idx, u_idx] = False
                
                F += 1
                inter_removes += 1
        
        # Convert adjacency matrix back to adjacency list
        # Include all nodes, even if they have no neighbors (preserve graph structure)
        G_prime = {}
        for u_idx in range(num_nodes):
            u = idx_to_node[u_idx]
            neighbors = set()
            for v_idx in range(num_nodes):
                if adj_matrix[u_idx, v_idx]:
                    v = idx_to_node[v_idx]
                    neighbors.add(v)
            # Always include the node, even if it has no neighbors
            G_prime[u] = neighbors
        
        execution_time = time.time() - start_time
        
        return AttackResult(
            attacked_graph=G_prime,
            flips_made=F,
            intra_adds=intra_adds,
            intra_removes=0,
            inter_adds=0,
            inter_removes=inter_removes,
            execution_time=execution_time
        )
    
    def intra_remove_inter_add_attack(
        self, 
        adj: Dict[int, Set[int]], 
        clustering_map: Dict[int, int], 
        n: int
    ) -> AttackResult:
        """
        Algorithm 2: Intra-Remove/Inter-Add Attack
        
        This attack removes edges within clusters and adds edges between clusters.
        The goal is to weaken intra-cluster connectivity while strengthening
        inter-cluster connectivity.
        
        Args:
            adj: Adjacency list representation of the graph
            clustering_map: Dictionary mapping node_id -> cluster_id
            n: Number of edge flips to perform
            
        Returns:
            AttackResult containing the attacked graph and statistics
        """
        start_time = time.time()
        
        # Validate inputs
        self._validate_inputs(adj, clustering_map, n)
        
        # Get all nodes and create node-to-index mapping
        all_nodes = sorted(list(self._get_all_nodes(adj)))
        num_nodes = len(all_nodes)
        node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
        idx_to_node = {idx: node for node, idx in node_to_idx.items()}
        
        # Convert adjacency list to adjacency matrix
        adj_matrix = np.zeros((num_nodes, num_nodes), dtype=bool)
        for u, neighbors in adj.items():
            u_idx = node_to_idx[u]
            for v in neighbors:
                v_idx = node_to_idx[v]
                adj_matrix[u_idx, v_idx] = True
        
        F = 0
        intra_removes = 0
        inter_adds = 0
        
        # Create reverse clustering map (cluster_id -> list of node indices)
        cluster_to_node_indices: Dict[int, List[int]] = {}
        for node, cluster in clustering_map.items():
            if node in node_to_idx:
                node_idx = node_to_idx[node]
                cluster_to_node_indices.setdefault(cluster, []).append(node_idx)
        
        # Get all clusters
        clusters = list(cluster_to_node_indices.keys())
        
        # Pre-compute and maintain candidate sets for efficiency (using indices)
        # Intra-remove candidates: edges within clusters
        intra_remove_candidates: List[Tuple[int, int]] = []
        for u_idx in range(num_nodes):
            u = idx_to_node[u_idx]
            u_cluster = clustering_map.get(u)
            if u_cluster is None:
                continue
            for v_idx in range(u_idx + 1, num_nodes):
                if adj_matrix[u_idx, v_idx]:
                    v = idx_to_node[v_idx]
                    v_cluster = clustering_map.get(v)
                    if v_cluster is not None and u_cluster == v_cluster:
                        intra_remove_candidates.append((u_idx, v_idx))
        
        # Pre-compute inter-add candidates: (cluster_pair -> list of (u_idx, v_idx) pairs)
        inter_add_candidates: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        if len(clusters) >= 2:
            for i, c1 in enumerate(clusters):
                for c2 in clusters[i + 1:]:
                    candidates = []
                    node_indices_c1 = cluster_to_node_indices[c1]
                    node_indices_c2 = cluster_to_node_indices[c2]
                    for u_idx in node_indices_c1:
                        for v_idx in node_indices_c2:
                            if not adj_matrix[u_idx, v_idx]:
                                candidates.append((u_idx, v_idx))
                    if candidates:
                        inter_add_candidates[(c1, c2)] = candidates
        
        while F < n:
            # Sample alpha ~ U(0,1)
            alpha = random.random()
            
            if alpha < 0.5:
                # Intra-remove: Remove edge within a cluster
                if not intra_remove_candidates:
                    break
                
                # Randomly select and remove from candidates
                idx = random.randrange(len(intra_remove_candidates))
                u_idx, v_idx = intra_remove_candidates.pop(idx)
                
                # Remove edge using matrix operations
                adj_matrix[u_idx, v_idx] = False
                adj_matrix[v_idx, u_idx] = False
                
                F += 1
                intra_removes += 1
            
            else:
                # Inter-add: Add edge between clusters
                if not inter_add_candidates:
                    break
                
                # Pick random cluster pair
                cluster_pair = random.choice(list(inter_add_candidates.keys()))
                candidates = inter_add_candidates[cluster_pair]
                
                if candidates:
                    # Randomly select and remove from candidates
                    idx = random.randrange(len(candidates))
                    u_idx, v_idx = candidates.pop(idx)
                    
                    # If no more candidates for this cluster pair, remove it
                    if not candidates:
                        del inter_add_candidates[cluster_pair]
                    
                    # Add edge using matrix operations
                    adj_matrix[u_idx, v_idx] = True
                    adj_matrix[v_idx, u_idx] = True
                    
                    F += 1
                    inter_adds += 1
        
        # Convert adjacency matrix back to adjacency list
        # Include all nodes, even if they have no neighbors (preserve graph structure)
        G_prime = {}
        for u_idx in range(num_nodes):
            u = idx_to_node[u_idx]
            neighbors = set()
            for v_idx in range(num_nodes):
                if adj_matrix[u_idx, v_idx]:
                    v = idx_to_node[v_idx]
                    neighbors.add(v)
            # Always include the node, even if it has no neighbors
            G_prime[u] = neighbors
        
        execution_time = time.time() - start_time
        
        return AttackResult(
            attacked_graph=G_prime,
            flips_made=F,
            intra_adds=0,
            intra_removes=intra_removes,
            inter_adds=inter_adds,
            inter_removes=0,
            execution_time=execution_time
        )
    
    def random_attack(
        self, 
        adj: Dict[int, Set[int]], 
        n: int
    ) -> AttackResult:
        """
        Algorithm 3: Random Attack
        
        This attack performs purely random edge flips without considering any
        clustering structure. It serves as a baseline comparison for cluster-based
        attacks. The attack randomly adds or removes edges with equal probability.
        
        Args:
            adj: Adjacency list representation of the graph
            n: Number of edge flips to perform
            
        Returns:
            AttackResult containing the attacked graph and statistics
        """
        start_time = time.time()
        
        # Validate inputs
        if n <= 0:
            raise ValueError("Number of flips n must be positive")
        
        if not adj:
            raise ValueError("Graph cannot be empty")
        
        # Get all nodes and create node-to-index mapping
        all_nodes = sorted(list(self._get_all_nodes(adj)))
        num_nodes = len(all_nodes)
        node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
        
        # Convert adjacency list to adjacency matrix
        adj_matrix = np.zeros((num_nodes, num_nodes), dtype=bool)
        for u, neighbors in adj.items():
            u_idx = node_to_idx[u]
            for v in neighbors:
                v_idx = node_to_idx[v]
                adj_matrix[u_idx, v_idx] = True
        
        F = 0
        edge_adds = 0
        edge_removes = 0
        
        while F < n:
            # Randomly select two different nodes
            u_idx, v_idx = np.random.choice(num_nodes, size=2, replace=False)
            
            # Flip the edge (XOR operation: if edge exists, remove it; if not, add it)
            if adj_matrix[u_idx, v_idx]:
                # Edge exists: remove it
                adj_matrix[u_idx, v_idx] = False
                adj_matrix[v_idx, u_idx] = False
                edge_removes += 1
            else:
                # Edge doesn't exist: add it
                adj_matrix[u_idx, v_idx] = True
                adj_matrix[v_idx, u_idx] = True
                edge_adds += 1
            
            F += 1
        
        # Convert adjacency matrix back to adjacency list
        # Include all nodes, even if they have no neighbors (preserve graph structure)
        G_prime = {}
        for u_idx in range(num_nodes):
            u = all_nodes[u_idx]
            neighbors = set()
            for v_idx in range(num_nodes):
                if adj_matrix[u_idx, v_idx]:
                    v = all_nodes[v_idx]
                    neighbors.add(v)
            # Always include the node, even if it has no neighbors
            G_prime[u] = neighbors
        
        execution_time = time.time() - start_time
        
        return AttackResult(
            attacked_graph=G_prime,
            flips_made=F,
            intra_adds=edge_adds,
            intra_removes=edge_removes,
            inter_adds=0,
            inter_removes=0,
            execution_time=execution_time
        )
    
    def get_graph_stats(self, adj: Dict[int, Set[int]]) -> Dict[str, Union[int, float]]:
        """Get basic statistics about a graph."""
        nodes = self._get_all_nodes(adj)
        edges = sum(len(neighbors) for neighbors in adj.values()) // 2
        degrees = [len(adj.get(node, set())) for node in nodes]
        
        return {
            'num_nodes': len(nodes),
            'num_edges': edges,
            'avg_degree': np.mean(degrees) if degrees else 0,
            'max_degree': max(degrees) if degrees else 0,
            'min_degree': min(degrees) if degrees else 0
        }
    
    def get_clustering_stats(self, clustering_map: Dict[int, int]) -> Dict[str, Union[int, float]]:
        """Get statistics about clustering."""
        clusters = list(set(clustering_map.values()))
        cluster_sizes = [sum(1 for c in clustering_map.values() if c == cluster) for cluster in clusters]
        
        return {
            'num_clusters': len(clusters),
            'avg_cluster_size': np.mean(cluster_sizes) if cluster_sizes else 0,
            'max_cluster_size': max(cluster_sizes) if cluster_sizes else 0,
            'min_cluster_size': min(cluster_sizes) if cluster_sizes else 0
        }


def create_simple_clustering(graph_nodes: Set[int], num_clusters: int) -> Dict[int, int]:
    """
    Create a simple clustering by dividing nodes into roughly equal clusters.
    
    Args:
        graph_nodes: Set of all nodes in the graph
        num_clusters: Number of clusters to create
        
    Returns:
        Dictionary mapping node_id -> cluster_id
    """
    nodes = sorted(list(graph_nodes))
    clustering_map = {}
    
    for i, node in enumerate(nodes):
        cluster_id = i % num_clusters
        clustering_map[node] = cluster_id
    
    return clustering_map


def demo_attacks():
    """Demonstrate the attack algorithms on a sample graph."""
    print("=" * 80)
    print("Graph Watermarking Attack Demo")
    print("=" * 80)
    print()
    
    # Create a simple test graph
    print("1. Creating test graph...")
    adj = {
        0: {1, 2, 3},
        1: {0, 2},
        2: {0, 1, 3},
        3: {0, 2, 4},
        4: {3, 5, 6},
        5: {4, 6},
        6: {4, 5, 7},
        7: {6, 8, 9},
        8: {7, 9},
        9: {7, 8}
    }
    
    attacker = GraphAttacker(random_seed=42)
    graph_stats = attacker.get_graph_stats(adj)
    print(f"   Graph: {graph_stats['num_nodes']} nodes, {graph_stats['num_edges']} edges")
    print(f"   Average degree: {graph_stats['avg_degree']:.1f}")
    print()
    
    # Create clustering
    print("2. Creating clustering...")
    graph_nodes = attacker._get_all_nodes(adj)
    clustering_map = create_simple_clustering(graph_nodes, num_clusters=3)
    clustering_stats = attacker.get_clustering_stats(clustering_map)
    print(f"   Clustering: {clustering_stats['num_clusters']} clusters")
    print(f"   Average cluster size: {clustering_stats['avg_cluster_size']:.1f}")
    print(f"   Cluster assignments: {clustering_map}")
    print()
    
    # Test Intra-Add/Inter-Remove Attack
    print("3. Intra-Add/Inter-Remove Attack")
    print("-" * 40)
    n_flips = 5
    result1 = attacker.intra_add_inter_remove_attack(adj, clustering_map, n_flips)
    
    print(f"   Target flips: {n_flips}")
    print(f"   Actual flips: {result1.flips_made}")
    print(f"   Intra-adds: {result1.intra_adds}")
    print(f"   Inter-removes: {result1.inter_removes}")
    print(f"   Execution time: {result1.execution_time:.4f}s")
    
    attacked_stats = attacker.get_graph_stats(result1.attacked_graph)
    print(f"   Attacked graph: {attacked_stats['num_nodes']} nodes, {attacked_stats['num_edges']} edges")
    print()
    
    # Test Intra-Remove/Inter-Add Attack
    print("4. Intra-Remove/Inter-Add Attack")
    print("-" * 40)
    result2 = attacker.intra_remove_inter_add_attack(adj, clustering_map, n_flips)
    
    print(f"   Target flips: {n_flips}")
    print(f"   Actual flips: {result2.flips_made}")
    print(f"   Intra-removes: {result2.intra_removes}")
    print(f"   Inter-adds: {result2.inter_adds}")
    print(f"   Execution time: {result2.execution_time:.4f}s")
    
    attacked_stats2 = attacker.get_graph_stats(result2.attacked_graph)
    print(f"   Attacked graph: {attacked_stats2['num_nodes']} nodes, {attacked_stats2['num_edges']} edges")
    print()
    
    # Test Random Attack
    print("5. Random Attack (Baseline)")
    print("-" * 40)
    result3 = attacker.random_attack(adj, n_flips)
    
    print(f"   Target flips: {n_flips}")
    print(f"   Actual flips: {result3.flips_made}")
    print(f"   Edge adds: {result3.intra_adds}")
    print(f"   Edge removes: {result3.intra_removes}")
    print(f"   Execution time: {result3.execution_time:.4f}s")
    
    attacked_stats3 = attacker.get_graph_stats(result3.attacked_graph)
    print(f"   Attacked graph: {attacked_stats3['num_nodes']} nodes, {attacked_stats3['num_edges']} edges")
    print()
    
    # Summary comparison
    print("6. Attack Comparison Summary")
    print("-" * 40)
    print(f"   Original graph: {graph_stats['num_edges']} edges")
    print(f"   Intra-Add/Inter-Remove: {attacked_stats['num_edges']} edges (delta: {attacked_stats['num_edges'] - graph_stats['num_edges']:+d})")
    print(f"   Intra-Remove/Inter-Add: {attacked_stats2['num_edges']} edges (delta: {attacked_stats2['num_edges'] - graph_stats['num_edges']:+d})")
    print(f"   Random Attack: {attacked_stats3['num_edges']} edges (delta: {attacked_stats3['num_edges'] - graph_stats['num_edges']:+d})")
    print()


if __name__ == "__main__":
    demo_attacks()
