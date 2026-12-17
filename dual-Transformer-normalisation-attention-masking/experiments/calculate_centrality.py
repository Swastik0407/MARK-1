
import sys
import csv
from pathlib import Path

import torch
import networkx as nx

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.graph_preprocessing import preprocess_graph


DATASETS = {
    "Books": "Books.pt",
    "Disney": "Disney.pt",
    "Reddit": "reddit.pt"
}

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "centrality"

REDDIT_BETWEENNESS_SAMPLES = 256
RANDOM_SEED = 42

FEATURE_NAMES = [
    "degree_centrality",
    "betweenness_centrality",
    "closeness_centrality",
    "local_clustering",
    "eigenvector_centrality"
]


# --------------------------------------------------
# 2. Calculate centrality features
# --------------------------------------------------

def calculate_centrality(G, dataset_name):

    print("\nCalculating degree centrality...")

    degree = nx.degree_centrality(G)

    print("Calculating betweenness centrality...")

    if dataset_name == "Reddit":

        betweenness = nx.betweenness_centrality(
            G,
            k=min(REDDIT_BETWEENNESS_SAMPLES, G.number_of_nodes()),
            normalized=True,
            seed=RANDOM_SEED
        )

    else:

        betweenness = nx.betweenness_centrality(
            G,
            normalized=True
        )

    print("Calculating closeness centrality...")

    closeness = nx.closeness_centrality(G)

    print("Calculating local clustering coefficient...")

    clustering = nx.clustering(G)

    # Calculate eigenvector centrality separately
    # for each connected component.

    print("Calculating component-wise eigenvector centrality...")

    eigenvector = {}

    components = sorted(
        nx.connected_components(G),
        key=lambda component: min(component)
    )

    for index, component in enumerate(components, start=1):

        subgraph = G.subgraph(component)

        component_scores = nx.eigenvector_centrality(
            subgraph,
            max_iter=2000,
            tol=1e-6
        )

        eigenvector.update(component_scores)

        print(
            f"  Component {index}/{len(components)} "
            f"completed ({len(component)} nodes)"
        )

    # Arrange all features in node-index order.

    features = torch.tensor(
        [
            [
                degree[node],
                betweenness[node],
                closeness[node],
                clustering[node],
                eigenvector[node]
            ]
            for node in range(G.number_of_nodes())
        ],
        dtype=torch.float32
    )

    if not torch.isfinite(features).all():
        raise ValueError(
            f"Non-finite centrality values in {dataset_name}"
        )

    return features


# --------------------------------------------------
# 3. Process one dataset
# --------------------------------------------------

def process_dataset(dataset_name, filename):

    print("\n" + "=" * 55)
    print(f"DATASET: {dataset_name}")
    print("=" * 55)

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

    # Apply identical graph preprocessing.

    x, edge_index, y = preprocess_graph(data)

    num_nodes = x.size(0)

    # Construct the undirected graph.

    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edge_index.t().tolist())

    print("\nGraph information:")
    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())
    print("Connected components:", nx.number_connected_components(G))

    # Calculate all five centrality features.

    structural_features = calculate_centrality(
        G,
        dataset_name
    )

    print("\nCentrality calculation completed!")
    print("Feature shape:", tuple(structural_features.shape))

    # Display statistics.

    print("\nFeature statistics:")

    for index, feature_name in enumerate(FEATURE_NAMES):

        column = structural_features[:, index]

        print(
            f"{feature_name}: "
            f"min={column.min().item():.6f}, "
            f"max={column.max().item():.6f}, "
            f"mean={column.mean().item():.6f}, "
            f"std={column.std().item():.6f}"
        )

    # Save results.

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tensor_path = OUTPUT_DIR / f"{dataset_name.lower()}_centrality.pt"
    csv_path = OUTPUT_DIR / f"{dataset_name.lower()}_centrality.csv"

    torch.save(
        {
            "features": structural_features,
            "feature_names": FEATURE_NAMES,
            "dataset": dataset_name,
            "num_nodes": num_nodes
        },
        tensor_path
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["node_id"] + FEATURE_NAMES)

        for node_id, row in enumerate(structural_features.tolist()):
            writer.writerow([node_id] + row)

    print("\nSaved files:")
    print(tensor_path)
    print(csv_path)

    return structural_features


# --------------------------------------------------
# 4. Main execution
# --------------------------------------------------

def main():

    print("STARTING CENTRALITY CALCULATIONS")
    print("Output directory:", OUTPUT_DIR)

    results = {}

    for dataset_name, filename in DATASETS.items():

        results[dataset_name] = process_dataset(
            dataset_name,
            filename
        )

    print("\n" + "=" * 55)
    print("ALL DATASETS PROCESSED SUCCESSFULLY")
    print("=" * 55)

    for name, features in results.items():

        print(
            f"{name}: "
            f"{tuple(features.shape)}"
        )


if __name__ == "__main__":
    main()
