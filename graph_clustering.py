"""
Graph Clustering Implementation

This module implements 9 different clustering algorithms for graph watermarking attack evaluation.
The methods span from foundational to modern approaches across different algorithmic paradigms.

Supported Methods:
1. Greedy Modularity - Foundational modularity optimization
2. Label Propagation - Simple, fast, local label spreading
3. Leiden - Modern improvement with better quality guarantees
4. Infomap - Information-theoretic, flow-based

Parameter Design:
- Methods requiring k: Use heuristic ('square_root' or 'logarithmic') or explicit k
- Methods with no parameters: Use library defaults
- Default heuristic: 'square_root' (k = sqrt(n_nodes))
"""

import random
import numpy as np
import networkx as nx
from typing import Dict, Set, Optional, Union, List
from dataclasses import dataclass
import time
import leidenalg
import infomap
import igraph as ig


@dataclass
class ClusteringResult:
    """Result of a clustering operation."""
    clustering_map: Dict[int, int]  # node_id -> cluster_id
    method_name: str                # Name of clustering method used
    num_clusters: int              # Number of clusters found
    execution_time: float          # Time taken to cluster
    parameters: Dict[str, Union[int, str]]  # Parameters used


class GraphClusterer:
    """
    Implements various graph clustering algorithms for attack evaluation.
    
    Supports multiple clustering methods. Handles parameter resolution with heuristics and explicit values.
    """
    
    def __init__(self, random_seed: Optional[int] = None):
        """Initialize the graph clusterer."""
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def _adjacency_to_networkx(self, adj: Dict[int, Set[int]]) -> nx.Graph:
        """Convert adjacency list to NetworkX graph."""
        G = nx.Graph()
        for node, neighbors in adj.items():
            G.add_node(node)
            for neighbor in neighbors:
                if node < neighbor:  # Avoid duplicate edges
                    G.add_edge(node, neighbor)
        return G
    
    def _adjacency_to_igraph(self, adj: Dict[int, Set[int]]):
        """Convert adjacency list to igraph graph."""
        # Get all nodes and edges
        nodes = set()
        edges = []
        for node, neighbors in adj.items():
            nodes.add(node)
            for neighbor in neighbors:
                if node < neighbor:  # Avoid duplicate edges
                    edges.append((node, neighbor))
                nodes.add(neighbor)
        
        # Create igraph
        G = ig.Graph()
        G.add_vertices(sorted(nodes))
        G.add_edges(edges)
        return G
    
    def _resolve_k(self, n_nodes: int, k: Optional[int], heuristic: str) -> int:
        """Resolve k parameter with priority: explicit k > heuristic > default."""
        if k is not None:
            # User explicitly specified k
            return max(2, k)
        
        elif heuristic == 'logarithmic':
            # Use logarithmic heuristic
            return max(2, int(np.log2(n_nodes)))
        
        else:  # heuristic == 'square_root' or default
            # Use square root heuristic (default)
            return max(2, int(np.sqrt(n_nodes)))
    
    def _validate_inputs(self, adj: Dict[int, Set[int]], method: str) -> None:
        """Validate input parameters."""
        if not adj:
            raise ValueError("Graph cannot be empty")
        
        if method not in self.get_available_methods():
            raise ValueError(f"Unknown clustering method: {method}")
    
    def get_available_methods(self) -> List[str]:
        """Get list of available clustering methods."""
        return ['greedy_modularity', 'leiden', 'infomap', 'label_propagation']
    
    def greedy_modularity(self, adj: Dict[int, Set[int]]) -> ClusteringResult:
        """Greedy Modularity clustering (Newman 2004)."""
        start_time = time.time()
        G = self._adjacency_to_networkx(adj)
        
        # Use networkx greedy modularity communities
        communities = list(nx.community.greedy_modularity_communities(G))
        
        # Convert to clustering map
        clustering_map = {}
        for cluster_id, community in enumerate(communities):
            for node in community:
                clustering_map[node] = cluster_id
        
        execution_time = time.time() - start_time
        
        return ClusteringResult(
            clustering_map=clustering_map,
            method_name='greedy_modularity',
            num_clusters=len(communities),
            execution_time=execution_time,
            parameters={}
        )
    
    def leiden(self, adj: Dict[int, Set[int]]) -> ClusteringResult:
        """Leiden clustering."""
        start_time = time.time()
        G = self._adjacency_to_networkx(adj)
        
        # Use leidenalg with igraph
        G_ig = self._adjacency_to_igraph(adj)
        partition = leidenalg.find_partition(G_ig, leidenalg.ModularityVertexPartition)
        
        # Convert to clustering map
        clustering_map = {}
        for cluster_id, community in enumerate(partition):
            for node_id in community:
                node_name = G_ig.vs[node_id]['name'] if 'name' in G_ig.vs[node_id].attributes() else node_id
                clustering_map[node_name] = cluster_id
        
        execution_time = time.time() - start_time
        
        return ClusteringResult(
            clustering_map=clustering_map,
            method_name='leiden',
            num_clusters=len(partition),
            execution_time=execution_time,
            parameters={}
        )
    
    def infomap_clustering(self, adj: Dict[int, Set[int]]) -> ClusteringResult:
        """Infomap clustering using information-theoretic approach."""
        start_time = time.time()
        G = self._adjacency_to_networkx(adj)
        
        # Create infomap object
        infomap_obj = infomap.Infomap("--two-level")
        
        # Add nodes and edges
        for node in G.nodes():
            infomap_obj.add_node(node)
        
        for edge in G.edges():
            infomap_obj.add_link(edge[0], edge[1])
        
        # Run clustering
        infomap_obj.run()
        
        # Extract clustering
        clustering_map = {}
        for node in infomap_obj.get_nodes():
            cluster_id = node.module_id
            clustering_map[node.node_id] = cluster_id
        
        execution_time = time.time() - start_time
        
        return ClusteringResult(
            clustering_map=clustering_map,
            method_name='infomap',
            num_clusters=len(set(clustering_map.values())),
            execution_time=execution_time,
            parameters={}
        )
    
    def label_propagation(self, adj: Dict[int, Set[int]]) -> ClusteringResult:
        """Label Propagation clustering using simple local label spreading."""
        start_time = time.time()
        G = self._adjacency_to_networkx(adj)
        
        # Use networkx label propagation
        communities = list(nx.community.label_propagation_communities(G))
        
        # Convert to clustering map
        clustering_map = {}
        for cluster_id, community in enumerate(communities):
            for node in community:
                clustering_map[node] = cluster_id
        
        execution_time = time.time() - start_time
        
        return ClusteringResult(
            clustering_map=clustering_map,
            method_name='label_propagation',
            num_clusters=len(communities),
            execution_time=execution_time,
            parameters={}
        )
    
    def cluster_graph(self, adj: Dict[int, Set[int]], method: str, k: Optional[int] = None, heuristic: str = 'square_root') -> ClusteringResult:
        """
        Cluster a graph using the specified method.
        
        Args:
            adj: Adjacency list representation of the graph
            method: Clustering algorithm name
            k: Number of clusters (if None, use heuristic)
            heuristic: Heuristic for k ('square_root' or 'logarithmic')
            
        Returns:
            ClusteringResult containing the clustering map and metadata
        """
        self._validate_inputs(adj, method)
        
        if method == 'greedy_modularity':
            return self.greedy_modularity(adj)
        elif method == 'leiden':
            return self.leiden(adj)
        elif method == 'infomap':
            return self.infomap_clustering(adj)
        elif method == 'label_propagation':
            return self.label_propagation(adj)
        else:
            raise ValueError(f"Unknown clustering method: {method}")


def demo_clustering():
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
    
    clusterer = GraphClusterer(random_seed=42)
    available_methods = clusterer.get_available_methods()
    
    print(f"   Graph: {len(adj)} nodes, {sum(len(neighbors) for neighbors in adj.values())//2} edges")
    print(f"   Available methods: {available_methods}")
    print()
    
    for method in available_methods:
        print(f"2. Testing {method} clustering...")
        try:
            result = clusterer.cluster_graph(adj, method)
            print(f"   Clusters: {result.num_clusters}")
            print(f"   Execution time: {result.execution_time:.4f}s")
            print(f"   Parameters: {result.parameters}")
            print(f"   Clustering map: {result.clustering_map}")
            print()
        except Exception as e:
            print(f"   Error: {e}")
            print()
    

if __name__ == "__main__":
    demo_clustering()
