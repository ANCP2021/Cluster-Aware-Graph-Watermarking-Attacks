# Cluster-Aware Attacks on Graph Watermarks

Code for the ESORICS 2025 paper *"Cluster-Aware Attacks on Graph Watermarks"*
([arXiv:2504.17971](https://arxiv.org/abs/2504.17971)).

We study the robustness of graph watermarking schemes against attackers that exploit community structure. The attacker clusters the watermarked graph, then strategically flips edges **within** and **between** clusters to remove the watermark while keeping the graph structurally similar to the original. We evaluate these attacks against two watermarking schemes (TGW and F&F) and compare them to a structure-agnostic random baseline.

## Repository layout

| File | What it does |
| --- | --- |
| `graph_attacks.py` | The attacks. Three algorithms: **intra-add / inter-remove**, **intra-remove / inter-add** (both cluster-aware), and **random** (baseline). |
| `graph_clustering.py` | Wraps four community-detection methods used to guide the attacks: greedy modularity, label propagation, Leiden, and Infomap. |
| `suitability.py` | Standalone check of whether a host graph meets the structural criteria for watermarking; also provides the graph file reader used by the pipelines. |
| `TGW/TGW.py` | Implementation of the **TGW** watermarking scheme (*Towards Graph Watermarks*), the first attack target. |
| `FF/FF.py` | Implementation of the **F&F** (Fourier-based) watermarking scheme, the second attack target. |
| `TGW_graph_pipeline.py` | End-to-end experiment: embed a TGW watermark, run all attacks at increasing flip budgets, log detection success + structural distortion to JSON. |
| `FF_graph_pipeline.py` | Same end-to-end experiment for the F&F scheme. |
| `clustering_attack_demo.py` | Minimal self-contained demo (synthetic graph → cluster → attack), useful as a starting point. |
| `TGW/demo.py` | Demo of the TGW scheme on its own (embed + detect, no attacks). |

## Setup

```bash
pip install numpy networkx python-igraph leidenalg infomap cryptography
```

Host graphs are plain edge-list files (whitespace-, comma-, or tab-separated; `#`/`%` comments and Matrix Market headers are handled). The experiments in the paper use public SNAP datasets (e.g. `facebook_combined.txt`, `as-caida20071105.txt`); download these separately.

## Running the pipeline

**1. (Optional) Check a graph is suitable for watermarking:**

```bash
python suitability.py path/to/graph.txt [delta]
```

**2. Run an attack experiment.** 

Each pipeline is driven by a configuration block at the top of the file — edit `GRAPH_FILE`, the clustering methods, flip budget, and scheme parameters there, then run:

```bash
python TGW_graph_pipeline.py     # attacks against the TGW scheme
python FF_graph_pipeline.py      # attacks against the F&F scheme
```

Each pipeline loads the host graph, embeds the watermark, verifies clean extraction, then sweeps the three attacks across the configured clustering methods at increasing edge-flip budgets (10 iterations per level). Results: watermark detection success rate, graph edit distance, dk-2 deviation, and clustering-coefficient change — are written to a `*_attack_results*.json` file next to the input graph.

To see the moving parts on a small synthetic graph without any setup:

```bash
python clustering_attack_demo.py
```

## Citation

```bibtex
@article{nemecek2025cluster,
  title={Cluster-Aware Attacks on Graph Watermarks},
  author={Nemecek, Alexander and Yilmaz, Emre and Ayday, Erman},
  journal={arXiv preprint arXiv:2504.17971},
  year={2025}
}
```
