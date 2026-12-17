
from pathlib import Path
import torch


DATASET_FILES = {
    "books": "Books.pt",
    "disney": "Disney.pt",
    "reddit": "Reddit.pt"
}


def load_dataset(dataset_name="books"):
    """
    Load a supported attributed graph dataset.

    Supported datasets: Books, Disney, Reddit.
    """

    dataset_name = dataset_name.lower()

    if dataset_name not in DATASET_FILES:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            f"Choose from: {list(DATASET_FILES.keys())}"
        )

    project_root = Path(__file__).resolve().parents[2]
    dataset_path = (
        project_root / "data" / "raw" /
        DATASET_FILES[dataset_name]
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"{dataset_name} dataset not found: {dataset_path}"
        )

    data = torch.load(
        dataset_path,
        map_location="cpu",
        weights_only=False
    )

    # Validate required attributes
    required_fields = ["x", "edge_index", "y"]

    for field in required_fields:
        if not hasattr(data, field):
            raise ValueError(
                f"Missing required dataset field: {field}"
            )

    # Validate tensor dimensions
    if data.x.dim() != 2:
        raise ValueError("Node features must be a 2D tensor.")

    if data.edge_index.dim() != 2 or data.edge_index.shape[0] != 2:
        raise ValueError(
            "edge_index must have shape [2, num_edges]."
        )

    if data.y.dim() != 1:
        raise ValueError("Node labels must be a 1D tensor.")

    if data.x.shape[0] != data.y.shape[0]:
        raise ValueError(
            "Node features and labels count mismatch."
        )

    print(f"{dataset_name.title()} dataset loaded successfully!")
    print("Nodes:", data.num_nodes)
    print("Edges:", data.num_edges)
    print("Node features:", data.num_node_features)

    return data


def load_books_dataset():
    """Backward-compatible Books dataset loader."""
    return load_dataset("books")
