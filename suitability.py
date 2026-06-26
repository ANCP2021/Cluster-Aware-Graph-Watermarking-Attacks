import networkx as nx
import math
import random
import sys
import os

def read_graph_from_file(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")
    
    is_directed = None
    edges = []
    is_matrix_market = False
    dimension_line_processed = False
    
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Check for Matrix Market format header
            if line.startswith('%%MatrixMarket'):
                is_matrix_market = True
                continue
            
            # Check for comments (both # and % for Matrix Market format)
            if line.startswith('#') or line.startswith('%'):
                line_lower = line.lower()
                if 'directed graph' in line_lower or ('directed' in line_lower and 'undirected' not in line_lower):
                    is_directed = True
                elif 'undirected' in line_lower:
                    is_directed = False
                continue
            
            # Skip header lines that look like column names
            line_lower = line.lower()
            if line_lower.startswith('fromnodeid') or (line_lower.startswith('from') and 'to' in line_lower):
                continue
            
            # Parse edge line (tab, space, or comma separated)
            # Try comma first, then whitespace
            if ',' in line:
                parts = [p.strip() for p in line.split(',')]
            else:
                parts = line.split()  # handles tabs and spaces
            if len(parts) < 2:
                continue
            
            # In Matrix Market format, skip the dimension line (3 numbers: rows cols nonzeros)
            if is_matrix_market and not dimension_line_processed and len(parts) == 3:
                try:
                    # Try to parse as integers to verify it's the dimension line
                    int(parts[0])
                    int(parts[1])
                    int(parts[2])
                    dimension_line_processed = True
                    continue
                except ValueError:
                    pass  # Not all integers, might be an edge with weight, continue parsing
            
            try:
                from_node = int(parts[0])
                to_node = int(parts[1])
                edges.append((from_node, to_node))
            except ValueError:
                # Skip lines that can't be parsed as integers
                continue
    
    # If direction wasn't determined from comments, default to undirected
    # (since we convert to undirected anyway for watermarking)
    if is_directed is None:
        is_directed = False
    
    # Create graph
    if is_directed:
        G = nx.DiGraph()
    else:
        G = nx.Graph()
    
    G.add_edges_from(edges)
    
    # For watermarking, we typically want undirected graphs
    # Convert directed to undirected if needed
    if is_directed:
        G = G.to_undirected()
    
    return G

def precompute_neighbors_in_D(G, D):
    """Precompute neighbor sets within D for efficiency"""
    D_set = set(D)
    neighbors_in_D = {}
    for node in D:
        neighbors_in_D[node] = set(G.neighbors(node)).intersection(D_set)
    return neighbors_in_D

def estimate_Dmax(G, D, k):
    neighbors_in_D = precompute_neighbors_in_D(G, D)
    best_density = -float('inf')
    
    for v in D:
        S_list = [v]
        S_set = {v}
        while len(S_list) < k:
            candidate_set = set()
            for s in S_list:
                candidate_set |= neighbors_in_D[s]
            candidate_set -= S_set
            
            if not candidate_set:
                break
            
            best_candidate = None
            best_count = -1
            for u in candidate_set:
                count = len(neighbors_in_D[u].intersection(S_set))
                if count > best_count:
                    best_count = count
                    best_candidate = u
            
            if best_candidate is None:
                break
            
            S_list.append(best_candidate)
            S_set.add(best_candidate)
        
        if len(S_list) == k:
            edge_count = sum(len(neighbors_in_D[u].intersection(S_set)) for u in S_list) / 2
            density = (2 * edge_count) / k
            best_density = max(best_density, density)
    
    return best_density if best_density != -float('inf') else None

def estimate_Dmin(G, D, k):
    neighbors_in_D = precompute_neighbors_in_D(G, D)
    best_density = float('inf')
    
    for v in D:
        S_list = [v]
        S_set = {v}
        while len(S_list) < k:
            candidate_set = set()
            for s in S_list:
                candidate_set |= neighbors_in_D[s]
            candidate_set -= S_set
            
            if not candidate_set:
                break  # Cannot extend this chain
            
            candidate = random.choice(list(candidate_set))
            S_list.append(candidate)
            S_set.add(candidate)
        
        if len(S_list) == k:
            edge_count = sum(len(neighbors_in_D[u].intersection(S_set)) for u in S_list) / 2
            density = (2 * edge_count) / k
            best_density = min(best_density, density)
    
    return best_density if best_density != float('inf') else None

def test_suitability(G, delta=0.3):
    """
    Test if graph G is suitable for watermarking based on:
    
    1. Node Degree Criterion:
       N_min(G) <= (k+1)/2 <= N_max(G)
       
    2. k-node Subgraph Density Criterion:
       D_min(k) <= watermark_avg_degree <= D_max(k)
       
    Where density is measured as average degree inside the subgraph.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    
    if n == 0:
        return False, "Graph has no nodes."
    
    # Calculate average degree
    avg_degree = (2 * m) / n if n > 0 else 0
    
    k = math.ceil((2 + delta) * math.log2(n))
    threshold = (k + 1) / 2.0

    degrees = [deg for _, deg in G.degree()]
    N_min = min(degrees)
    N_max = max(degrees)
    
    # Print all requested metrics
    print("=" * 60)
    print("GRAPH SUITABILITY ANALYSIS")
    print("=" * 60)
    print(f"Number of nodes: {n}")
    print(f"Number of edges: {m}")
    print(f"Average degree: {avg_degree:.4f}")
    print(f"k: {k}")
    print(f"(k+1)/2: {threshold:.4f}")
    print(f"N_min(G): {N_min}")
    print(f"N_max(G): {N_max}")
    print("=" * 60)
    
    degree_criterion = (N_min <= threshold <= N_max)
    print(f"\nDegree criterion: N_min(G) <= (k+1)/2 <= N_max(G)")
    print(f"  {N_min} ≤ {threshold:.4f} ≤ {N_max}")
    print(f"  Result: {degree_criterion}")
    
    if not degree_criterion:
        print(f"\nD_min(k): N/A")
        print(f"D_max(k): N/A")
        return False, "Node degree criterion not satisfied."
    
    # Get nodes with degree >= threshold
    D = [node for node, d in G.degree() if d >= threshold]
    if len(D) < k:
        print(f"\nD_min(k): N/A")
        print(f"D_max(k): N/A")
        return False, f"Not enough nodes above threshold. Need {k}, have {len(D)}."
    
    print(f"\nFound {len(D)} nodes with degree >= {threshold:.4f}")
    print("Estimating D_min(k) and D_max(k)...")
    
    # Estimate density range
    D_min = estimate_Dmin(G, D, k)
    D_max = estimate_Dmax(G, D, k)
    
    print(f"D_min(k): {D_min:.4f}" if D_min is not None else "D_min(k): N/A")
    print(f"D_max(k): {D_max:.4f}" if D_max is not None else "D_max(k): N/A")
    
    if D_max is None or D_min is None:
        return False, "Could not find valid k-node subgraphs in candidate set D."
    
    watermark_density = (math.comb(k, 2) + k - 1) / 2.0
    subgraph_density_criterion = (D_min * k / 2.0) <= watermark_density <= ((D_max * k / 2.0) ** 2)
    
    print("\nSampled candidate k-node subgraph edge counts: min =", (D_min * k / 2.0), "and max =", ((D_max * k / 2.0)))
    print("Watermark:", watermark_density)
    print("Density criterion satisfied:", subgraph_density_criterion)
    
    if not subgraph_density_criterion:
        return False, "Subgraph density criterion not satisfied."
    
    print("\nGraph is suitable for watermarking.")
    print("=" * 60)
    return True, "Graph is suitable for watermarking."

def main():
    """Main function to handle command-line arguments"""
    if len(sys.argv) < 2:
        print("Usage: python suitability.py <graph_file> [delta]")
        print("  graph_file: Path to graph file (e.g., ../Email-Enron.txt)")
        print("  delta: Optional parameter for k calculation (default: 0.3)")
        sys.exit(1)
    
    filename = sys.argv[1]
    delta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    
    try:
        print(f"Reading graph from: {filename}")
        G = read_graph_from_file(filename)
        print(f"Graph loaded successfully.\n")
        
        is_suitable, message = test_suitability(G, delta=delta)
        
        if not is_suitable:
            print(f"\n{message}")
            sys.exit(1)
        else:
            print(f"\n{message}")
            sys.exit(0)
            
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error processing graph: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()