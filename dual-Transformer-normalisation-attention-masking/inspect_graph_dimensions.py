
import torch

files = {
    "Books": "data/raw/Books.pt",
    "Disney": "data/raw/Disney.pt",
    "Reddit": "data/raw/reddit.pt"
}

for name, path in files.items():

    print("\n" + "=" * 60)
    print("DATASET:", name)
    print("=" * 60)

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("\nComplete Data Object:")
    print(data)

    print("\nNumber of Nodes:", data.num_nodes)

    print("Number of Edges:", data.edge_index.shape[1])

    print("Edge Index Shape:", data.edge_index.shape)

    print("Node Feature Shape:", data.x.shape)

    print("Label Shape:", data.y.shape)

    print("Feature Data Type:", data.x.dtype)

    print("Label Data Type:", data.y.dtype)

    print("Feature Dimensions:", data.x.shape[1])

    print("Minimum Node Index:", data.edge_index.min().item())

    print("Maximum Node Index:", data.edge_index.max().item())

    print("Number of Anomalies:",
          int(data.y.sum().item()))

    print("Number of Normal Nodes:",
          int((data.y == 0).sum().item()))
