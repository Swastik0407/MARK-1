import torch
import torch.nn as nn


class LearnableTopKAttributeAttention(nn.Module):
    """
    Learnable Top-K Attribute Attention (LTK-AA) with Straight-Through Estimator (STE)
    and optional Gumbel-Top-K sampling during training.

    Learns a shared global importance score per input attribute across the graph
    without using ground-truth anomaly labels.
    """

    def __init__(
        self,
        num_features: int,
        keep_ratio: float = 0.5,
        gumbel_tau: float = 1.0,
        use_gumbel: bool = True,
    ):
        super().__init__()
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")

        self.num_features = num_features
        self.keep_ratio = keep_ratio
        self.gumbel_tau = gumbel_tau
        self.use_gumbel = use_gumbel

        # Learnable global feature importance logits
        self.importance_logits = nn.Parameter(torch.zeros(num_features))

    def get_k(self) -> int:
        return max(1, min(self.num_features, int(round(self.keep_ratio * self.num_features))))

    def get_importance_scores(self) -> torch.Tensor:
        """Return deterministic learned importance scores in (0, 1)."""
        return torch.sigmoid(self.importance_logits)

    def forward(self, x: torch.Tensor):
        k = self.get_k()
        scores = self.get_importance_scores()

        if k == self.num_features:
            hard_mask = torch.ones(self.num_features, device=x.device, dtype=x.dtype)
            # Keep gradients flowing through scores even at 100% retention
            mask_ste = hard_mask - scores.detach() + scores
            selected_indices = torch.arange(self.num_features, device=x.device)
            return x * mask_ste.unsqueeze(0), scores, hard_mask, selected_indices

        if self.training and self.use_gumbel:
            eps = 1e-10
            u = torch.rand_like(self.importance_logits).clamp(min=eps, max=1.0 - eps)
            gumbel_noise = -torch.log(-torch.log(u))
            perturbed_logits = (self.importance_logits + gumbel_noise) / self.gumbel_tau
            selection_scores = torch.sigmoid(perturbed_logits)
        else:
            selection_scores = scores

        _, selected_indices = torch.topk(selection_scores, k=k, largest=True)
        hard_mask = torch.zeros(self.num_features, device=x.device, dtype=x.dtype)
        hard_mask.scatter_(0, selected_indices, 1.0)

        # Straight-Through Estimator: binary forward pass, smooth gradient backward
        mask_ste = hard_mask - selection_scores.detach() + selection_scores
        x_selected = x * mask_ste.unsqueeze(0)

        return x_selected, scores, hard_mask, selected_indices
