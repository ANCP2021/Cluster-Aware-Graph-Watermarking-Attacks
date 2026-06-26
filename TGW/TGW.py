from __future__ import annotations
import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Optional, Tuple, Union, Set, Iterable, List, Dict
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.asymmetric import padding, rsa, ec, utils as asym_utils
from cryptography.hazmat.primitives.asymmetric.utils import Prehashed
from cryptography.exceptions import InvalidSignature
import os
import time
import math
import random

Node = Union[int, str]
Adjacency = Dict[Node, Set[Node]]

@dataclass(frozen=True)
class SeedResult:
    omega_bytes: bytes
    omega_int: int

@dataclass(frozen=True)
class WatermarkGraph:
    k: int                       # number of nodes in Watermark Graph W_i
    p: float                     # edge probability
    edges: Set[Tuple[int, int]]  # undirected edges on node indices [0..k-1]; store as (i<j)
    node_order: Tuple[int, ...]  # (v1,...,vk) represented as indices 0..k-1

@dataclass(frozen=True)
class PlacementResult:
    X: Tuple[Node, ...]                 # ordered nodes (x1,...,xk) from G
    S_edges: Set[Tuple[int, int]]       # induced edges among positions [0..k-1], stored as (i<j)

@dataclass(frozen=True)
class EmbeddingResult:
    G_w: Adjacency                 # watermarked (possibly anonymized) graph
    X_old: Tuple[Node, ...]        # ordered placement nodes before anonymization
    X_new: Tuple[Node, ...]        # same nodes after anonymization (or equal if reassign_ids=False)
    id_map: Dict[Node, Node]       # old_id -> new_id (identity map if reassign_ids=False)

@dataclass(frozen=True)
class MultiEmbeddingResult:
    G_w: Adjacency                 # watermarked (possibly anonymized) graph
    placements: List[Tuple[Node, ...]]  # m ordered placement node sets before anonymization
    placements_new: List[Tuple[Node, ...]]  # m ordered placement node sets after anonymization
    id_map: Dict[Node, Node]       # old_id -> new_id (identity map if reassign_ids=False)


class GraphWatermarker:
    """
    Implements the graph watermarking algorithm from "Towards Graph Watermarks" paper.
    
    This class provides the core functionality for embedding watermarks into graphs
    to establish ownership and detect unauthorized use. The algorithm consists of
    four main steps:
    
    1. Generate Omega_i: Derive a deterministic seed from user signature and graph key
    2. Generate Watermark Graph Wi: Create a unique Erdos-Renyi graph G(k,p)
    3. Select Watermark Placement: Use NSDhash to deterministically select nodes
    4. Embed Watermark: XOR the watermark graph into the host graph and optionally anonymize
    
    The watermarking process is designed to be:
    - Deterministic: Same inputs always produce same watermark
    - Secure: Requires both graph key and user signature
    - Robust: Resistant to common graph modifications
    - Unobtrusive: Minimal impact on graph structure and properties
    """
    
    def __init__(self, graph_key: bytes):
        """
        Initialize the graph watermarker with the data owner's secret key.
        
        Args:
            graph_key: K_G - The data owner's secret graph key (opaque byte string).
                      This key is used to derive deterministic seeds and must be
                      kept secret by the data owner. Recommended: 32 random bytes.
                      
        Raises:
            ValueError: If graph_key is not a non-empty bytes object
            
        Note:
            The graph key K_G is a critical security parameter. It should be:
            - Generated using cryptographically secure random number generator
            - Stored securely by the data owner
            - Never shared with users or third parties
            - Used consistently across all watermarking operations
        """
        if not isinstance(graph_key, (bytes, bytearray)) or len(graph_key) == 0:
            raise ValueError("graph_key (K_G) must be non-empty bytes")
        # Normalize to bytes
        self.graph_key = bytes(graph_key)

    # Utilities
    @staticmethod
    def _serialize_timestamp(t: Union[int, float, str, bytes]) -> bytes:
        if isinstance(t, (int, float)):
            # Use integer seconds if it was an int; otherwise preserve float as string to avoid rounding differences
            if isinstance(t, int):
                return str(t).encode("utf-8")
            else:
                # Keep a stable repr for floats
                return ("{:.9f}".format(t)).encode("utf-8")
        elif isinstance(t, str):
            return t.encode("utf-8")
        elif isinstance(t, (bytes, bytearray)):
            return bytes(t)
        else:
            # Fall back to JSON (e.g., datetime serialized by caller)
            return json.dumps(t, separators=(",", ":"), sort_keys=True).encode("utf-8")

    # Step 1: Generate Omega_i 
    def generate_seed(
        self,
        user_public_key_pem: Union[str, bytes],
        signed_timestamp: bytes,
        timestamp: Union[int, float, str, bytes],
        *,
        sig_scheme: str = "RSA-PSS-SHA256",
    ) -> SeedResult:
        """
        Step 1: Generate Omega_i - Derive deterministic seed from user signature and graph key.
        
        This implements the first step of the watermarking algorithm from the paper.
        The seed Omega_i is derived by combining the user's valid signature with the
        data owner's secret graph key using HKDF (HMAC-based Key Derivation Function).
        
        Process:
        1. Verify the user's signature K_i^priv(T) using their public key K_i^pub
        2. If valid, combine the signature with timestamp T
        3. Use HKDF-SHA256 with graph key K_G as salt to derive Omega_i
        4. Return both the raw bytes and integer representation for different uses
        
        Args:
            user_public_key_pem: K_i^pub - User's public key in PEM format
            signed_timestamp: K_i^priv(T) - User's signature of timestamp T
            timestamp: T - The timestamp that was signed by the user
            sig_scheme: Signature scheme to use ("RSA-PSS-SHA256" or "ECDSA-SHA256")
            
        Returns:
            SeedResult: Contains omega_bytes (32 bytes) and omega_int (256-bit integer)
            
        Raises:
            ValueError: If signature verification fails or invalid parameters
            
        Security Notes:
            - The signature verification ensures only the legitimate user can generate Omega_i
            - HKDF provides cryptographic security and domain separation
            - The graph key K_G must remain secret to prevent forgery
            - Omega_i is deterministic: same inputs always produce same seed
        """
        if not isinstance(signed_timestamp, (bytes, bytearray)) or len(signed_timestamp) == 0:
            raise ValueError("signed_timestamp must be non-empty bytes")

        # Serialize T exactly as sent (stable, unambiguous encoding)
        T_bytes = self._serialize_timestamp(timestamp)

        # Verify K_i^priv(T) using K_i^pub
        pub = serialization.load_pem_public_key(
            user_public_key_pem if isinstance(user_public_key_pem, (bytes, bytearray)) else user_public_key_pem.encode("utf-8")
        )

        try:
            if sig_scheme.upper().startswith("RSA"):
                if not isinstance(pub, rsa.RSAPublicKey):
                    raise ValueError("Provided public key is not RSA; set sig_scheme='ECDSA-SHA256' if using EC keys.")
                pub.verify(
                    signed_timestamp,
                    T_bytes,
                    padding.PSS(
                        mgf=padding.MGF1(hashes.SHA256()),
                        salt_length=padding.PSS.MAX_LENGTH,
                    ),
                    hashes.SHA256(),
                )
            elif sig_scheme.upper().startswith("ECDSA"):
                if not isinstance(pub, ec.EllipticCurvePublicKey):
                    raise ValueError("Provided public key is not EC; set sig_scheme='RSA-PSS-SHA256' if using RSA keys.")
                pub.verify(
                    signed_timestamp,
                    T_bytes,
                    ec.ECDSA(hashes.SHA256()),
                )
            else:
                raise ValueError(f"Unsupported sig_scheme: {sig_scheme}")
        except InvalidSignature as e:
            # Mismatch indicates potential malicious user
            raise ValueError("Signature verification failed for timestamp T.") from e

        # Combine valid signature with graph key K_G -> Omega_i
        # Use HKDF-SHA256 with salt=K_G, info label fixed. Input keying material is the signature || T_bytes.
        input_keying_material = signed_timestamp + T_bytes
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=32,  # 256-bit seed
            salt=self.graph_key,
            info=b"graph-watermark-omega",
        )
        omega = hkdf.derive(input_keying_material)

        # Deterministic integer seed for PRNGs
        omega_int = int.from_bytes(omega, byteorder="big", signed=False)
        return SeedResult(omega_bytes=omega, omega_int=omega_int)

    def generate_watermark_graph(
        self,
        n: int,
        seed: SeedResult,
        *,
        p: float = 0.5,
        delta: float = 0.3,
        k: Optional[int] = None,
        namespace_label: bytes = b"Wi"  # used to derive a distinct sub-seed from Omega_i
    ) -> WatermarkGraph:
        """
        Step 2: Generate Watermark Graph Wi - Create unique Erdos-Renyi graph G(k,p).
        
        This implements the second step of the watermarking algorithm from the paper.
        The watermark graph Wi is a random graph that serves as the unique identifier
        for the user. It is generated deterministically from the seed Omega_i.
        
        Process:
        1. Compute the minimum required size k based on uniqueness bounds
        2. Derive a deterministic sub-seed from Omega_i using namespace separation
        3. Generate Erdős-Rényi graph G(k,p) where each edge exists with probability p
        4. Return the watermark graph with its structural properties
        
        Uniqueness Bounds (from paper):
        - For p = 0.5: k >= (2 + δ) * log_2(n)
        - For other p: k >= (2 + δ) * log(n) / log(q) where q = 1/max(p, 1-p)
        
        Args:
            n: Number of nodes in the host graph G
            seed: Omega_i - Deterministic seed from Step 1
            p: Edge probability for Erdos-Renyi graph (0 < p < 1)
            delta: Security parameter for uniqueness bounds (delta > 0)
            k: Optional fixed size for watermark graph (must satisfy uniqueness bounds)
            namespace_label: Label for domain separation in PRNG
            
        Returns:
            WatermarkGraph: Contains k, p, edges, and node_order
            
        Raises:
            ValueError: If parameters are invalid or k violates uniqueness bounds
            
        Notes:
            - The watermark graph is unique to the user and timestamp
            - Larger k provides better uniqueness but requires more nodes in host graph
            - The graph structure is deterministic given the same inputs
            - Edges are stored as (i,j) where i < j for undirected graphs
        """
        if n <= 0:
            raise ValueError("n must be positive (number of nodes in host graph G).")
        if not (0.0 < p < 1.0):
            raise ValueError("p must be in (0,1).")
        if delta <= 0:
            raise ValueError("delta must be > 0.")

        # Compute recommended k if not provided
        if k is None:
            if p == 0.5:
                k_req = math.ceil((2.0 + delta) * (math.log(n, 2)))
            else:
                q = 1.0 / max(p, 1.0 - p)
                # log base q
                k_req = math.ceil((2.0 + delta) * (math.log(n) / math.log(q)))
            k = k_req
        else:
            # Validate provided k meets the uniqueness bound
            if p == 0.5:
                k_min = math.ceil((2.0 + delta) * (math.log(n, 2)))
            else:
                q = 1.0 / max(p, 1.0 - p)
                k_min = math.ceil((2.0 + delta) * (math.log(n) / math.log(q)))
            if k < k_min:
                raise ValueError(f"Provided k={k} violates uniqueness bound; need k >= {k_min} for n={n}, p={p}, delta={delta}.")

        # Derive a namespaced PRNG seed from Omega_i to keep streams separate and reproducible
        sub_seed_bytes = hashlib.sha256(seed.omega_bytes + b"|" + namespace_label).digest()
        sub_seed_int = int.from_bytes(sub_seed_bytes, "big", signed=False)
        rnd = random.Random(sub_seed_int)

        # Generate G(k,p)
        edges: Set[Tuple[int, int]] = set()
        # Node order v1..vk corresponds to indices 0..k-1
        for i in range(k):
            # j>i to avoid duplicates; undirected simple graph
            for j in range(i + 1, k):
                # coin flip with probability p
                if rnd.random() < p:
                    edges.add((i, j))

        return WatermarkGraph(
            k=k,
            p=p,
            edges=edges,
            node_order=tuple(range(k)),  # v1..vk
        )

    def _nsd_label(self, adj: Adjacency, v: Node, *, bucket_size: int = 1) -> str:
        """Return NSD label for v: sorted (optionally bucketized) neighbor degrees joined by '-'.
        If v has no neighbors, returns ''.
        bucket_size=1 means no bucketization; otherwise degree d is mapped to floor(d / bucket_size).
        """
        nbrs = adj.get(v, set())
        if not nbrs:
            return ""  # no neighbors
        # Degree of each neighbor is len(adj[u]); ensure missing keys treated as 0
        degs = [len(adj.get(u, set())) for u in nbrs]
        if bucket_size and bucket_size > 1:
            # Bucketize neighbor degrees to reduce sensitivity
            degs = [d // bucket_size for d in degs]
        degs.sort()
        return "-".join(str(d) for d in degs)

    def _sha1_int(self, data: bytes) -> int:
        """SHA-1 as required by the paper; return big-endian integer."""
        return int.from_bytes(hashlib.sha1(data).digest(), "big", signed=False)

    def compute_nsdhash_map(self, adj: Adjacency) -> Dict[Node, Tuple[str, int]]:
        """
        For each node v in G, compute (NSD label, NSDhash as SHA-1 int).
        Deterministic given 'adj'.
        """
        out: Dict[Node, Tuple[str, int]] = {}
        for v in adj.keys():
            # For placement/selection we keep strict labels (no bucketization)
            label = self._nsd_label(adj, v, bucket_size=1)
            h = self._sha1_int(label.encode("utf-8"))
            out[v] = (label, h)
        return out

    def select_watermark_placement(
        self,
        adj: Adjacency,
        seed: SeedResult,
        *,
        k: int,
        namespace_label: bytes = b"NSD-select"
    ) -> PlacementResult:
        """
        Step 3: Select Watermark Placement - Use NSDhash to deterministically select nodes.
        
        This implements the third step of the watermarking algorithm from the paper.
        The algorithm uses Neighbor Set Degree (NSD) hashing to select k nodes from the
        host graph where the watermark will be embedded. This ensures deterministic
        placement while being robust to graph modifications.
        
        Process:
        1. Compute NSDhash for each node in the host graph
        2. Compute a keyed score for each node using the strict scheme:
           score(v) = SHA-1( Omega_i || '|' || namespace_label || '|' || NSDhash(v) )
        3. Stably sort all nodes by score(v) (tie-break by deterministic node-id order)
        4. Select the first k nodes as X = (x_1..x_k)
        5. Compute the induced subgraph edges among selected nodes
        6. Return the ordered node selection and edge structure
        
        NSDhash Computation:
        - For each node v, get its neighbors
        - Compute degree of each neighbor
        - Sort degrees and join with '-' to form NSD label
        - Hash the label using SHA-1 to get NSDhash
        
        Args:
            adj: Adjacency list representation of host graph G
            seed: Omega_i - Deterministic seed from Step 1
            k: Number of nodes to select (must match watermark graph size)
            namespace_label: Label for domain separation in PRNG
            
        Returns:
            PlacementResult: Contains ordered nodes X and induced edges S_edges
            
        Raises:
            ValueError: If k is invalid or exceeds number of nodes
            
        Notes:
            - Selection is deterministic given the same graph and seed
            - NSDhash provides robustness against local graph modifications
            - Collision handling ensures all k nodes are selected
            - Induced edges are computed over position indices [0..k-1]
        """
        if k <= 0:
            raise ValueError("k must be positive")
        n = len(adj)
        if k > n:
            raise ValueError(f"k={k} exceeds number of nodes n={n}")

        # Compute NSD hashes and keyed scores for all nodes
        nsd_map = self.compute_nsdhash_map(adj)

        def node_stable_key(v: Node) -> Tuple[str, str]:
            # Deterministic, ID-agnostic tiebreaker: type then string form
            return (str(type(v)), str(v))

        scored_nodes: List[Tuple[int, Node]] = []
        for v, (_, nsd_h) in nsd_map.items():
            nsd_bytes = nsd_h.to_bytes(20, byteorder="big", signed=False)  # SHA-1 is 20 bytes
            payload = seed.omega_bytes + b"|" + namespace_label + b"|" + nsd_bytes
            score = int.from_bytes(hashlib.sha1(payload).digest(), "big", signed=False)
            scored_nodes.append((score, v))

        # Stable sort by (score, tie-breaker)
        scored_nodes.sort(key=lambda sv: (sv[0], node_stable_key(sv[1])))

        # Take the first k nodes
        X: List[Node] = [v for (_, v) in scored_nodes[:k]]

        # Build induced subgraph edges over positions [0..k-1]
        pos = {node: i for i, node in enumerate(X)}
        S_edges: Set[Tuple[int, int]] = set()
        for i in range(k):
            vi = X[i]
            for vj in adj.get(vi, set()):
                j = pos.get(vj, None)
                if j is not None and j > i:
                    S_edges.add((i, j))

        return PlacementResult(X=tuple(X), S_edges=S_edges)

    def select_multiple_watermark_placements(
        self,
        adj: Adjacency,
        seed: SeedResult,
        *,
        k: int,
        m: int,
        namespace_label: bytes = b"NSD-select"
    ) -> List[PlacementResult]:
        """
        Select m disjoint watermark placements for redundancy.
        
        This implements the redundancy improvement from the paper by selecting m
        disjoint subgraphs S1, S2, ..., Sm from the original graph G. Each subgraph
        will contain the same watermark graph Wi, greatly increasing the probability
        of locating at least one unmodified copy during extraction.
        
        Process:
        1. Compute NSDhash for each node in the host graph
        2. Compute keyed scores for all nodes
        3. Stably sort all nodes by score
        4. Select m disjoint sets of k nodes each
        5. Return m placement results
        
        Args:
            adj: Adjacency list representation of host graph G
            seed: Omega_i - Deterministic seed from Step 1
            k: Number of nodes to select per placement (must match watermark graph size)
            m: Number of disjoint placements to create
            namespace_label: Label for domain separation in PRNG
            
        Returns:
            List[PlacementResult]: m disjoint placement results
            
        Raises:
            ValueError: If k*m exceeds number of nodes or invalid parameters
            
        Notes:
            - All m placements are deterministic given the same inputs
            - Placements are disjoint (no shared nodes)
            - Each placement uses the same watermark graph Wi
            - Redundancy improves robustness against attacks
        """
        if k <= 0 or m <= 0:
            raise ValueError("k and m must be positive")
        n = len(adj)
        if k * m > n:
            raise ValueError(f"k*m={k*m} exceeds number of nodes n={n}")

        # Compute NSD hashes and keyed scores for all nodes
        nsd_map = self.compute_nsdhash_map(adj)

        def node_stable_key(v: Node) -> Tuple[str, str]:
            return (str(type(v)), str(v))

        scored_nodes: List[Tuple[int, Node]] = []
        for v, (_, nsd_h) in nsd_map.items():
            nsd_bytes = nsd_h.to_bytes(20, byteorder="big", signed=False)
            payload = seed.omega_bytes + b"|" + namespace_label + b"|" + nsd_bytes
            score = int.from_bytes(hashlib.sha1(payload).digest(), "big", signed=False)
            scored_nodes.append((score, v))

        # Stable sort by (score, tie-breaker)
        scored_nodes.sort(key=lambda sv: (sv[0], node_stable_key(sv[1])))

        # Select m disjoint sets of k nodes each
        placements: List[PlacementResult] = []
        used_nodes: Set[Node] = set()
        
        for placement_idx in range(m):
            X: List[Node] = []
            start_idx = placement_idx * k
            
            # Select k nodes starting from start_idx, skipping used nodes
            for i in range(len(scored_nodes)):
                if len(X) >= k:
                    break
                node = scored_nodes[(start_idx + i) % len(scored_nodes)][1]
                if node not in used_nodes:
                    X.append(node)
                    used_nodes.add(node)
            
            if len(X) < k:
                raise ValueError(f"Could not find {k} unused nodes for placement {placement_idx}")
            
            # Build induced subgraph edges for this placement
            pos = {node: i for i, node in enumerate(X)}
            S_edges: Set[Tuple[int, int]] = set()
            for i in range(k):
                vi = X[i]
                for vj in adj.get(vi, set()):
                    j = pos.get(vj, None)
                    if j is not None and j > i:
                        S_edges.add((i, j))

            placements.append(PlacementResult(X=tuple(X), S_edges=S_edges))

        return placements

    def _toggle_edge(self, adj: Adjacency, u: Node, v: Node) -> None:
        """Toggle an undirected simple edge {u,v} in-place."""
        if u == v:
            return
        if v in adj.get(u, set()):
            adj[u].remove(v)
            adj[v].remove(u)
        else:
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    def _copy_adj(self, adj: Adjacency) -> Adjacency:
        """Lightweight adjacency copy."""
        return {u: set(vs) for u, vs in adj.items()}

    def embed_xor_into_subgraph(
        self,
        adj: Adjacency,
        placement: PlacementResult,
        Wi: WatermarkGraph,
        *,
        connect_path: bool = True,
        in_place: bool = False
    ) -> Adjacency:
        if Wi.k != len(placement.X):
            raise ValueError("Wi.k must equal |X| from placement.")
        k = Wi.k
        X = placement.X
        Gm = adj if in_place else self._copy_adj(adj)

        # XOR step: toggle edges in S wherever Wi has an edge
        for (i, j) in Wi.edges:
            xi, xj = X[i], X[j]
            self._toggle_edge(Gm, xi, xj)

        # Connectivity path: explicitly add (x_i, x_{i+1})
        if connect_path and k >= 2:
            for i in range(k - 1):
                u, v = X[i], X[i + 1]
                if v not in Gm.get(u, set()):
                    Gm.setdefault(u, set()).add(v)
                    Gm.setdefault(v, set()).add(u)

        return Gm

    def reassign_node_ids(
        self,
        adj: Adjacency,
        *,
        seed: Optional[SeedResult] = None,
        namespace_label: bytes = b"shuffle-ids",
    ) -> Tuple[Adjacency, Dict[Node, Node]]:
        nodes = list(adj.keys())

        # Build permutation order
        if seed is not None:
            sub_seed = hashlib.sha256(seed.omega_bytes + b"|" + namespace_label).digest()
            rnd = random.Random(int.from_bytes(sub_seed, "big"))
        else:
            rnd = random.Random()  # nondeterministic

        # Map to new integer IDs [0..n-1] by shuffling
        new_labels = list(range(len(nodes)))
        rnd.shuffle(new_labels)
        id_map: Dict[Node, Node] = {old: new for old, new in zip(nodes, new_labels)}

        # Rebuild adjacency with new IDs
        G_new: Adjacency = {id_map[u]: set() for u in nodes}
        for u, nbrs in adj.items():
            u2 = id_map[u]
            for v in nbrs:
                v2 = id_map[v]
                if u2 != v2:
                    G_new[u2].add(v2)
                    G_new.setdefault(v2, set()).add(u2)

        return G_new, id_map

    def embed_watermark(
        self,
        adj: Adjacency,
        placement: PlacementResult,
        Wi: WatermarkGraph,
        *,
        connect_path: bool = True,
        reassign_ids: bool = True,
        seed: Optional[SeedResult] = None,
    ) -> EmbeddingResult:
        """
        Step 4: Embed Watermark - XOR watermark graph into host graph and optionally anonymize.
        
        This implements the fourth and final step of the watermarking algorithm from the paper.
        The watermark is embedded by XORing the watermark graph structure into the selected
        subgraph of the host graph. Optionally, node IDs can be reassigned for anonymization.
        
        Process:
        1. XOR the watermark graph Wi into the selected subgraph
        2. Optionally add connectivity path between consecutive nodes
        3. Optionally reassign node IDs deterministically for anonymization
        4. Return the watermarked graph with mapping information
        
        XOR Embedding:
        - For each edge (i,j) in Wi, toggle the edge between nodes X[i] and X[j]
        - If edge exists in host graph, remove it; if not, add it
        - This creates a unique pattern that can be detected later
        
        Args:
            adj: Adjacency list of host graph G
            placement: Node selection and edges from Step 3
            Wi: Watermark graph from Step 2
            connect_path: Whether to add path connecting consecutive nodes
            reassign_ids: Whether to anonymize by reassigning node IDs
            seed: Omega_i for deterministic ID reassignment
            
        Returns:
            EmbeddingResult: Contains watermarked graph, node mappings, and ID map
            
        Notes:
            - XOR embedding is reversible and preserves graph properties
            - Connectivity path ensures watermark subgraph remains connected
            - ID reassignment provides anonymization while preserving structure
            - The watermark is embedded but not easily detectable
        """
        G_marked = self.embed_xor_into_subgraph(adj, placement, Wi, connect_path=connect_path, in_place=False)

        if reassign_ids:
            G_w, id_map = self.reassign_node_ids(G_marked, seed=seed)
            X_new = tuple(id_map[x] for x in placement.X)
        else:
            G_w = G_marked
            id_map = {u: u for u in G_marked.keys()}
            X_new = placement.X

        return EmbeddingResult(G_w=G_w, X_old=placement.X, X_new=X_new, id_map=id_map)

    def embed_multiple_watermarks(
        self,
        adj: Adjacency,
        placements: List[PlacementResult],
        Wi: WatermarkGraph,
        *,
        connect_path: bool = True,
        reassign_ids: bool = True,
        seed: Optional[SeedResult] = None,
    ) -> MultiEmbeddingResult:
        """
        Step 4: Embed Multiple Watermarks - XOR watermark graph into m disjoint subgraphs.
        
        This implements the redundancy improvement from the paper by embedding the same
        watermark graph Wi into m disjoint subgraphs S1, S2, ..., Sm. This greatly
        increases the probability of locating at least one unmodified copy during
        extraction, even in the presence of attacks.
        
        Process:
        1. XOR the watermark graph Wi into each of the m selected subgraphs
        2. Optionally add connectivity path between consecutive nodes in each subgraph
        3. Optionally reassign node IDs deterministically for anonymization
        4. Return the watermarked graph with mapping information for all m placements
        
        Args:
            adj: Adjacency list of host graph G
            placements: List of m placement results from select_multiple_watermark_placements
            Wi: Watermark graph from Step 2
            connect_path: Whether to add path connecting consecutive nodes in each subgraph
            reassign_ids: Whether to anonymize by reassigning node IDs
            seed: Omega_i for deterministic ID reassignment
            
        Returns:
            MultiEmbeddingResult: Contains watermarked graph, node mappings for all m placements, and ID map
            
        Notes:
            - Each of the m subgraphs contains the same watermark structure
            - Redundancy improves robustness against attacks
            - False positive rate becomes 1 - (1 - P(E))^m
            - Watermark uniqueness remains 1 - P(E)
        """
        if not placements:
            raise ValueError("placements list cannot be empty")
        
        # Start with a copy of the original graph
        G_marked = self._copy_adj(adj)
        
        # Embed watermark into each of the m subgraphs
        for placement in placements:
            G_marked = self.embed_xor_into_subgraph(
                G_marked, placement, Wi, connect_path=connect_path, in_place=True
            )

        if reassign_ids:
            G_w, id_map = self.reassign_node_ids(G_marked, seed=seed)
            placements_new = [tuple(id_map[x] for x in placement.X) for placement in placements]
        else:
            G_w = G_marked
            id_map = {u: u for u in G_marked.keys()}
            placements_new = [placement.X for placement in placements]

        return MultiEmbeddingResult(
            G_w=G_w,
            placements=[placement.X for placement in placements],
            placements_new=placements_new,
            id_map=id_map
        )


    def reconstruct_clean_view(
        self,
        G_orig: Adjacency,
        seed: SeedResult,
        *,
        k: int,
        p: float,
        delta: float = 0.3,
        bucket_size: int = 1,
    ) -> Tuple[WatermarkGraph, PlacementResult, Set[Tuple[int, int]], Dict[int, str]]:
        """
        Step 1: Reconstruct Clean View - Regenerate watermark from original graph and user signature.
        
        This implements the first step of the watermark detection algorithm from the paper.
        The data owner uses the original graph G, graph key K_G, and user's signature K_i^priv(T)
        to regenerate the watermark graph W_i and identify the modified subgraph S^{W_i}.
        
        Process:
        1. Regenerate Omega_i from user signature and graph key (reuse from embedding)
        2. Regenerate watermark graph W_i using same parameters as embedding
        3. Identify the k ordered nodes from original graph G using NSDhash
        4. Create "clean" version by XORing watermark into original graph
        5. Extract NSD labels and subgraph structure S^{W_i} from clean version
        
        The "clean" version represents what the watermarked graph would look like
        before any potential modifications or attacks.
        
        Args:
            G_orig: Original host graph G (before watermarking)
            seed: Omega_i - Deterministic seed derived from user signature and graph key
            k: Size of watermark graph (must match embedding parameters)
            p: Edge probability for watermark graph (must match embedding parameters)
            delta: Security parameter for uniqueness bounds (must match embedding parameters)
            
        Returns:
            Tuple containing:
            - Wi: Regenerated watermark graph W_i
            - placement: Node selection and edges from original graph
            - SWi_edges: Modified subgraph S^{W_i} edges (indices 0..k-1)
            - labels_clean: NSD labels for each position in clean version
            
        Notes:
            - All parameters must match those used during embedding
            - The clean view represents the expected watermark structure
            - NSD labels are computed on the clean version for comparison
            - This step is deterministic given the same inputs
        """
        # Step 1a: Regenerate watermark graph W_i using same parameters as embedding
        Wi = self.generate_watermark_graph(
            n=len(G_orig),
            seed=seed,
            p=p,
            delta=delta,
            k=k,
        )

        # Step 1b: Identify the k ordered nodes from original graph G using NSDhash
        placement = self.select_watermark_placement(G_orig, seed, k=Wi.k)

        # Step 1c: Create "clean" version by XORing watermark into original graph
        # This represents what the watermarked graph should look like
        G_clean = self.embed_xor_into_subgraph(
            G_orig,
            placement=placement,
            Wi=Wi,
            connect_path=True,
            in_place=False,
        )

        # Step 1d: Extract (optionally bucketized) NSD labels and subgraph structure S^{W_i} from clean version
        labels_clean: Dict[int, str] = {}
        SWi_edges: Set[Tuple[int, int]] = set()
        X = placement.X
        k_ = Wi.k

        # Compute (optionally bucketized) NSD labels for each position in the clean version
        for i in range(k_):
            xi = X[i]
            labels_clean[i] = self._nsd_label(G_clean, xi, bucket_size=bucket_size)
            
            # Extract edges in the modified subgraph S^{W_i}
            nbrs = G_clean.get(xi, set())
            if not nbrs:
                continue
            for j in range(i + 1, k_):
                xj = X[j]
                if xj in nbrs:
                    SWi_edges.add((i, j))

        return Wi, placement, SWi_edges, labels_clean


    def build_candidate_lists(
        self,
        G_prime: Adjacency,
        labels_clean: Dict[int, str],
        *,
        k: int,
        bucket_size: int = 1,
        approx_match: bool = False,
        theta: float = 1.0,
    ) -> Dict[int, Set[int]]:
        """
        Step 2a: Build Candidate Lists - Identify candidate nodes for each watermark position.
        
        This implements the first part of Step 2 of the watermark detection algorithm.
        For each watermark position i, we identify all nodes in the target graph G'
        that have the same NSD label as position i in the clean version.
        
        Process:
        1. Compute (optionally bucketized) NSD labels for all nodes in target graph G'
        2. Group nodes by their NSD labels into buckets
        3. For each watermark position i, select nodes by:
           - Exact match when approx_match=False (default strict)
           - Approximate match when approx_match=True: overlap(bucketized_label(v), label_i) >= theta
        4. Return candidate lists C_i for each position
        
        Args:
            G_prime: Target graph G' (potentially modified watermarked graph)
            labels_clean: NSD labels from clean version (from Step 1)
            k: Number of watermark positions
            bucket_size: Degree bucket size for label computation on G' (1 = no bucketization)
            approx_match: Enable approximate label matching
            theta: Overlap threshold in [0,1]; fraction of label_i tokens that must appear in candidate label
            
        Returns:
            Dict[int, Set[int]]: Candidate lists C_i for each position i
            
        Notes:
            - Multiple nodes can have the same NSD label (collisions)
            - This step produces initial candidate lists that may be large
            - Pruning in Step 2b will reduce the search space significantly
        """
        # Step 2a.1: Compute (optionally bucketized) NSD labels for all nodes in G'
        bucket: Dict[str, Set[int]] = {}
        cache_labels_gprime: Dict[int, str] = {}
        for v in G_prime:
            lbl = self._nsd_label(G_prime, v, bucket_size=bucket_size)
            cache_labels_gprime[v] = lbl
            bucket.setdefault(lbl, set()).add(v)

        # Step 2a.2: Build candidate lists by matching NSD labels
        candidates: Dict[int, Set[int]] = {}
        for i in range(k):
            lbl_i = labels_clean[i]
            # labels_clean already contains bucketized labels from reconstruct_clean_view
            # No need to bucketize again here
            lbl_i_bucket = lbl_i

            if not approx_match:
                # Exact match on possibly bucketized strings
                candidates[i] = set(bucket.get(lbl_i_bucket, set()))
            else:
                # Approximate match: overlap fraction >= theta
                # Define overlap as |tokens(lbl_i_bucket) ∩ tokens(lbl_v)| / |tokens(lbl_i_bucket)|
                base_tokens: List[str] = [] if lbl_i_bucket == "" else lbl_i_bucket.split('-')
                base_len = len(base_tokens)
                if base_len == 0:
                    # If clean label is empty, accept nodes with empty label only (or all if theta==0)
                    if theta <= 0.0:
                        candidates[i] = set(G_prime.keys())
                    else:
                        candidates[i] = set(bucket.get("", set()))
                    continue

                base_multiset: Dict[str, int] = {}
                for t in base_tokens:
                    base_multiset[t] = base_multiset.get(t, 0) + 1

                matched: Set[int] = set()
                for v, lbl_v in cache_labels_gprime.items():
                    if lbl_v == "":
                        overlap = 0.0
                    else:
                        cand_tokens = lbl_v.split('-')
                        # Compute multiset overlap count
                        need = dict(base_multiset)
                        count = 0
                        for ct in cand_tokens:
                            if ct in need and need[ct] > 0:
                                need[ct] -= 1
                                count += 1
                        overlap = count / float(base_len)
                    if overlap >= theta:
                        matched.add(v)
                candidates[i] = matched
        
        return candidates

    def prune_candidates_by_connectivity(
        self,
        G_prime: Adjacency,
        candidates: Dict[int, Set[int]],
        SWi_edges: Set[Tuple[int, int]],
        *,
        max_passes: int = 5,
    ) -> Dict[int, Set[int]]:
        """
        Step 2b: Prune Candidates by Connectivity - Reduce search space using edge constraints.
        
        This implements the second part of Step 2 of the watermark detection algorithm.
        We use the connectivity structure from the clean version to prune candidate lists.
        If two positions i and j are connected in the clean version, we remove candidates
        that don't maintain this connectivity in the target graph G'.
        
        Process:
        1. For each edge (i,j) in the clean subgraph S^{W_i}
        2. Remove candidates from C_i that have no edge with any candidate in C_j
        3. Remove candidates from C_j that have no edge with any candidate in C_i
        4. Repeat until no more candidates can be pruned
        
        Args:
            G_prime: Target graph G' (potentially modified watermarked graph)
            candidates: Initial candidate lists from Step 2a
            SWi_edges: Edges in clean subgraph S^{W_i} (from Step 1)
            max_passes: Maximum number of pruning iterations
            
        Returns:
            Dict[int, Set[int]]: Pruned candidate lists C_i for each position i
            
        Notes:
            - This step dramatically reduces the search space
            - Pruning is based on connectivity constraints from clean version
            - Multiple passes may be needed for convergence
            - Empty candidate lists indicate potential watermark absence
        """
        # Step 2b.1: Normalize edge directions (ensure i < j)
        Epos = {(min(i, j), max(i, j)) for (i, j) in SWi_edges}
        C = {i: set(vs) for i, vs in candidates.items()}

        def prune_once() -> bool:
            """
            Perform one iteration of connectivity-based pruning.
            Returns True if any candidates were removed, False otherwise.
            """
            changed = False
            
            # Step 2b.2: For each edge (i,j) in clean subgraph
            for (i, j) in Epos:
                Ci, Cj = C.get(i, set()), C.get(j, set())
                if not Ci or not Cj:
                    continue

                # Step 2b.3: Prune candidates from C_i
                keep_i = set()
                for u in Ci:
                    nbrs_u = G_prime.get(u, set())
                    # Keep u if it has edge with any candidate in C_j
                    if any((v in nbrs_u) for v in Cj):
                        keep_i.add(u)
                
                if len(keep_i) != len(Ci):
                    C[i] = keep_i
                    changed = True

                # Step 2b.4: Prune candidates from C_j
                Ci = C.get(i, set())  # Update after potential pruning
                keep_j = set()
                for v in Cj:
                    nbrs_v = G_prime.get(v, set())
                    # Keep v if it has edge with any candidate in C_i
                    if any((u in nbrs_v) for u in Ci):
                        keep_j.add(v)
                
                if len(keep_j) != len(Cj):
                    C[j] = keep_j
                    changed = True
            
            return changed

        # Step 2b.5: Iterate until convergence or max passes reached
        for _ in range(max_passes):
            if not prune_once():
                break

        return C


    def detect_watermark_subgraph(
        self,
        G_prime: Adjacency,
        SWi_edges: Set[Tuple[int, int]],
        candidates: Dict[int, Set[int]],
        *,
        L: int = 0,
    ) -> Optional[List[int]]:
        """
        Step 3: Recursive Backtracking Detection - Find S^{W_i} on target graph G'.
        
        Implements Algorithm 1 from the paper with optional approximate matching.
        Given the pruned candidate lists and the clean subgraph structure S^{W_i},
        recursively enumerate combinations consistent with the edge constraints.
        
        When L=0 (default), uses strict matching where all edges must match exactly.
        When L>0, uses approximate matching where up to L edge differences are allowed.
        
        Definitions:
        - Positions are indices i in [0..k-1] corresponding to x_i in X
        - SWi_edges contains edges (i,j) with i<j indicating edges between positions
        - candidates[i] is the set of node IDs in G' that could serve as y_i
        - Y is the partial assignment list [y_0, ..., y_{m-1}] for first m positions
        - L is the maximum number of edge differences allowed (0 = strict matching)
        
        Args:
            G_prime: Target graph G' (potentially modified watermarked graph)
            SWi_edges: Edges in clean subgraph S^{W_i} over positions [0..k-1]
            candidates: Pruned candidate lists for each position
            L: Maximum edge differences allowed (0 = strict, >0 = approximate)
            
        Returns:
            Optional[List[int]]: A full assignment Y of length k mapping each
            position i to a concrete node ID in G' if found; otherwise None.
        """
        # Normalize edges for fast lookup
        SWi_norm = {(min(i, j), max(i, j)) for (i, j) in SWi_edges}

        # Order positions 0..k-1; for efficiency, we can try smaller candidate sets first
        positions = list(range(len(candidates)))
        positions.sort(key=lambda i: len(candidates.get(i, set())))

        assignment: List[Optional[int]] = [None] * len(positions)
        used: Set[int] = set()

        # Map from sorted-order index back to original position index
        sorted_to_pos = {s_idx: pos for s_idx, pos in enumerate(positions)}

        def consistent(s_idx: int, c: int) -> bool:
            """Check consistency of assigning node c to position at sorted index s_idx."""
            pos_i = sorted_to_pos[s_idx]
            # Check uniqueness
            if c in used:
                return False
            
            if L == 0:
                # Strict matching: all edges must match exactly
                for prev_s in range(s_idx):
                    y_prev = assignment[prev_s]
                    if y_prev is None:
                        continue
                    pos_j = sorted_to_pos[prev_s]
                    i, j = (pos_i, pos_j) if pos_i < pos_j else (pos_j, pos_i)
                    edge_in_S = (i, j) in SWi_norm
                    # Presence in G'
                    edge_in_G = y_prev in G_prime.get(c, set()) if pos_j < pos_i else c in G_prime.get(y_prev, set())
                    if edge_in_G != edge_in_S:
                        return False
                return True
            else:
                # Approximate matching: count edge differences
                edge_differences = 0
                for prev_s in range(s_idx):
                    y_prev = assignment[prev_s]
                    if y_prev is None:
                        continue
                    pos_j = sorted_to_pos[prev_s]
                    i, j = (pos_i, pos_j) if pos_i < pos_j else (pos_j, pos_i)
                    edge_in_S = (i, j) in SWi_norm
                    # Presence in G'
                    edge_in_G = y_prev in G_prime.get(c, set()) if pos_j < pos_i else c in G_prime.get(y_prev, set())
                    if edge_in_G != edge_in_S:
                        edge_differences += 1
                        if edge_differences > L:
                            return False
            return True

        def backtrack(s_idx: int) -> bool:
            if s_idx == len(positions):
                return True
            pos_i = sorted_to_pos[s_idx]
            for c in candidates.get(pos_i, set()):
                if not consistent(s_idx, c):
                    continue
                assignment[s_idx] = c
                used.add(c)
                if backtrack(s_idx + 1):
                    return True
                used.remove(c)
                assignment[s_idx] = None
            return False

        if not backtrack(0):
            return None

        # Reorder assignment back to original position order
        pos_to_value: Dict[int, int] = {sorted_to_pos[s_idx]: assignment[s_idx] for s_idx in range(len(positions)) if assignment[s_idx] is not None}
        result: List[int] = [pos_to_value[i] for i in range(len(positions))]
        return result

    def detect_multiple_watermarks(
        self,
        G_prime: Adjacency,
        SWi_edges: Set[Tuple[int, int]],
        candidates: Dict[int, Set[int]],
        *,
        m: int = 1,
        L: int = 0,
    ) -> Optional[List[int]]:
        """
        Detect any of m embedded watermarks using recursive backtracking.
        
        This implements the detection for the redundancy improvement from the paper.
        Instead of searching for a single watermark, we search for any of the m
        embedded watermarks. The first successful detection is returned.
        
        Args:
            G_prime: Target graph G' (potentially modified watermarked graph)
            SWi_edges: Edges in clean subgraph S^{W_i} over positions [0..k-1]
            candidates: Pruned candidate lists for each position
            m: Number of embedded watermarks to search for
            
        Returns:
            Optional[List[int]]: A full assignment Y of length k mapping each
            position i to a concrete node ID in G' if found; otherwise None.
        """
        # For now, we use the same detection algorithm as single watermark
        # In practice, with m>1, we might want to search for all m and return
        # the one with highest confidence, but for simplicity we return the first found
        return self.detect_watermark_subgraph(G_prime, SWi_edges, candidates, L=L)
