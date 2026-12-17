
import sys
from pathlib import Path

import torch
import networkx as nx

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.graph_preprocessing import preprocess_graph


DATASETS = {
    "Books": "Books.pt",
    "Disney": "Disney.pt",
    "Reddit": "reddit.pt"
}


def inspect_dataset(name, filename):

    print(f"\n{'=' * 45}")
    print(f"DATASET: {name}")
    print(f"{'=' * 45}")

    # Load dataset
    dataset_path = PROJECT_ROOT / "data" / "raw" / filename

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    data = torch.load(
        dataset_path,
        map_location="cpu",
        weights_only=False
    )

    # Apply common graph preprocessing
    x, edge_index, y = preprocess_graph(data)

    # Construct undirected graph
    G = nx.Graph()
    G.add_nodes_from(range(x.size(0)))
    G.add_edges_from(edge_index.t().tolist())

    # Calculate connected components
    components = list(nx.connected_components(G))

    component_sizes = sorted(
        [len(component) for component in components],
        reverse=True
    )

    # Display graph properties
    print("\nCentrality Graph Properties")
    print("-" * 35)

    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())
    print("Connected components:", len(components))
    print("Largest component:", component_sizes[0])
    print("Smallest component:", component_sizes[-1])
    print("Is connected:", nx.is_connected(G))
    print("Isolated nodes:", len(list(nx.isolates(G))))


def main():

    for name, filename in DATASETS.items():
        inspect_dataset(name, filename)


if __name__ == "__main__":
    main()
