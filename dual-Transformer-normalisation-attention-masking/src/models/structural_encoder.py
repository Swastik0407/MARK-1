
import torch
import torch.nn as nn


class StructuralEncoder(nn.Module):

    def __init__(
        self,
        input_dim=5,
        hidden_size=64,
        ffn_size=128,
        num_heads=4,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        # Project the 5 structural features into hidden space
        self.input_projection = nn.Linear(input_dim, hidden_size)

        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=ffn_size,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, structural_features, adjacency):

        # structural_features: [num_nodes, 5]
        # adjacency: [num_nodes, num_nodes]

        num_nodes = structural_features.size(0)

        # Validate adjacency dimensions
        if adjacency.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"Expected adjacency shape ({num_nodes}, {num_nodes}), "
                f"but received {tuple(adjacency.shape)}"
            )

        # Project structural features
        x = self.input_projection(structural_features)

        # Build graph attention mask:
        # Connected nodes can attend to each other.
        # Self-attention is also allowed.
        adjacency = adjacency.to(
            device=structural_features.device
        )

        allowed_connections = adjacency > 0
        allowed_connections = allowed_connections.clone()

        allowed_connections.fill_diagonal_(True)

        # True means attention is blocked in PyTorch Transformer
        attention_mask = ~allowed_connections

        # Add batch dimension
        x = x.unsqueeze(0)

        # Graph-aware Transformer processing
        x = self.transformer_encoder(
            x,
            mask=attention_mask
        )

        # Remove batch dimension
        x = x.squeeze(0)

        # Normalize and apply dropout
        x = self.layer_norm(x)
        x = self.dropout(x)

        # Output: [num_nodes, hidden_size]
        return x
