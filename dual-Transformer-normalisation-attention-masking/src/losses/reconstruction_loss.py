
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualReconstructionLoss(nn.Module):

    def __init__(
        self,
        lambda_attribute=1.0,
        lambda_structure=1.0,
        alpha=0.5
    ):
        super().__init__()

        self.lambda_attribute = lambda_attribute
        self.lambda_structure = lambda_structure
        self.alpha = alpha

    def forward(self, x, x_hat, a, a_logits, mask_indices=None):

        # Reconstructed adjacency probabilities A_hat
        a_hat = torch.sigmoid(a_logits)

        if mask_indices is not None and len(mask_indices) > 0:
            x_eval = x[mask_indices]
            x_hat_eval = x_hat[mask_indices]
            a_eval = a[mask_indices]
            a_hat_eval = a_hat[mask_indices]
        else:
            x_eval = x
            x_hat_eval = x_hat
            a_eval = a
            a_hat_eval = a_hat

        # 1. Per-node L2 attribute reconstruction error: ||x_i - x_hat_i||_2
        attribute_errors = torch.sqrt(
            torch.sum((x_eval - x_hat_eval) ** 2, dim=1) + 1e-12
        )
        attribute_loss = torch.mean(attribute_errors)

        # 2. Per-node L2 structural reconstruction error: ||a_i - a_hat_i||_2
        structural_errors = torch.sqrt(
            torch.sum((a_eval - a_hat_eval) ** 2, dim=1) + 1e-12
        )
        structural_loss = torch.mean(structural_errors)

        # 3. Combined loss: (1 - alpha) * ||a_i - a_hat_i||_2 + alpha * ||x_i - x_hat_i||_2
        total_loss = (
            (1.0 - self.alpha) * structural_loss
            + self.alpha * attribute_loss
        )

        return {
            "total_loss": total_loss,
            "attribute_loss": attribute_loss,
            "structural_loss": structural_loss,
            "positive_weight": torch.tensor(1.0, device=a.device)
        }
