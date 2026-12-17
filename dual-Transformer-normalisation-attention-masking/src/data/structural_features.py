
import torch
import networkx as nx


STRUCTURAL_FEATURE_NAMES = (
    "degree",
    "betweenness",
    "eigenvector",
    "closeness",
    "clustering",
)


def extract_structural_features(edge_index, num_nodes, feature_names=None):
    """
    Extract five structural features for every node:

    1. Degree
    2. Betweenness Centrality
    3. Eigenvector Centrality
    4. Closeness Centrality
    5. Local Clustering Coefficient

    Returns:
        structural_features: [num_nodes, 5]
    """

    # 1. Construct directed graph
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))

    edges = edge_index.t().cpu().tolist()
    G.add_edges_from(edges)

    # 2. Degree
    degree_dict = dict(G.degree())

    # 3. Betweenness Centrality
    betweenness_dict = nx.betweenness_centrality(
        G,
        normalized=True
    )

    # 4. Eigenvector Centrality (fallback to PageRank if power iteration fails to converge)
    try:
        eigenvector_dict = nx.eigenvector_centrality(
            G,
            max_iter=1000,
            tol=1e-6
        )
    except nx.PowerIterationFailedConvergence:
        eigenvector_dict = nx.pagerank(G)

    # 5. Closeness Centrality
    closeness_dict = nx.closeness_centrality(G)

    # 6. Local Clustering Coefficient
    clustering_dict = nx.clustering(G)

    # 7. Convert dictionaries into tensors
    node_degree = torch.tensor(
        [degree_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    betweenness = torch.tensor(
        [betweenness_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    eigenvector = torch.tensor(
        [eigenvector_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    closeness = torch.tensor(
        [closeness_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    clustering = torch.tensor(
        [clustering_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    # Keep a stable feature-name-to-column mapping for ablation runs.
    feature_tensors = {
        "degree": node_degree,
        "betweenness": betweenness,
        "eigenvector": eigenvector,
        "closeness": closeness,
        "clustering": clustering,
    }
    if feature_names is None:
        feature_names = STRUCTURAL_FEATURE_NAMES
    else:
        feature_names = tuple(name.strip().lower() for name in feature_names)
        unknown = sorted(set(feature_names) - set(STRUCTURAL_FEATURE_NAMES))
        if unknown:
            raise ValueError(
                f"Unknown structural features: {unknown}. "
                f"Choose from: {list(STRUCTURAL_FEATURE_NAMES)}"
            )
        if not feature_names:
            raise ValueError("Select at least one structural feature.")
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("Structural feature names must be unique.")

    structural_features = torch.stack(
        [feature_tensors[name] for name in feature_names],
        dim=1
    )

    # 9. Z-score normalize each structural feature independently
    feature_mean = structural_features.mean(dim=0, keepdim=True)
    feature_std = structural_features.std(dim=0, keepdim=True)
    feature_std = torch.where(
        feature_std < 1e-8,
        torch.ones_like(feature_std),
        feature_std
    )
    structural_features = (structural_features - feature_mean) / feature_std

    print("\nStructural features extracted!")
    print("Structural feature shape:",
          structural_features.shape)
    print("Selected structural features:", ", ".join(feature_names))

    return structural_features
