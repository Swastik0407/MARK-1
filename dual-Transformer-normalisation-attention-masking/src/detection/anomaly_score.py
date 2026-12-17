
import torch


def calculate_anomaly_scores(x, x_hat, adjacency, a_logits, alpha=0.5):
    """
    Calculate per-node L2 attribute and structural reconstruction errors,
    and final score:
        score_final(v_i) = (1 - alpha) * ||a_i - a_hat_i||_2 + alpha * ||x_i - x_hat_i||_2

    Returns:
        attribute_error: [N]
        structural_error: [N]
        combined_score: [N]
    """

    num_nodes = adjacency.size(0)

    if x.shape != x_hat.shape:
        raise ValueError("Original and reconstructed features must match.")

    if adjacency.shape != a_logits.shape:
        raise ValueError("Adjacency and reconstructed logits must match.")

    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError("Adjacency must be a square matrix.")

    # 1. Attribute reconstruction error: ||x_i - x_hat_i||_2
    attribute_error = torch.linalg.vector_norm(
        x - x_hat,
        ord=2,
        dim=1
    )

    # 2. Structural reconstruction error: ||a_i - a_hat_i||_2
    a_hat = torch.sigmoid(a_logits)
    structural_error = torch.linalg.vector_norm(
        adjacency - a_hat,
        ord=2,
        dim=1
    )

    # 3. Final node anomaly score
    combined_score = (
        (1.0 - alpha) * structural_error
        + alpha * attribute_error
    )

    return {
        "attribute_error": attribute_error,
        "structural_error": structural_error,
        "combined_score": combined_score
    }
