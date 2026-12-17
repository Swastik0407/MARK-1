
import torch
import torch.nn as nn

from src.models.attribute_encoder import AttributeEncoder
from src.models.structural_encoder import StructuralEncoder
from src.models.attribute_decoder import AttributeDecoder
from src.models.structural_decoder import StructuralDecoder
from src.models.ltk_aa import LearnableTopKAttributeAttention


class DualTransformer(nn.Module):

    def __init__(
        self,
        input_dim=21,
        structural_dim=5,
        hidden_size=64,
        ffn_size=128,
        num_heads=4,
        num_layers=2,
        decoder_hidden_size=32,
        dropout=0.1,
        use_ltk_aa=False,
        keep_ratio=0.5,
        gumbel_tau=1.0,
        use_gumbel=True
    ):
        super().__init__()

        self.use_ltk_aa = use_ltk_aa
        if self.use_ltk_aa:
            self.ltk_aa = LearnableTopKAttributeAttention(
                num_features=input_dim,
                keep_ratio=keep_ratio,
                gumbel_tau=gumbel_tau,
                use_gumbel=use_gumbel
            )
        else:
            self.ltk_aa = None

        # Learnable node-level mask tokens (separate for attribute and structural branches)
        self.attr_mask_token = nn.Parameter(torch.randn(1, hidden_size) * 0.02)
        self.struct_mask_token = nn.Parameter(torch.randn(1, hidden_size) * 0.02)

        # Attribute Encoder
        self.attribute_encoder = AttributeEncoder(
            input_dim=input_dim,
            hidden_size=hidden_size,
            ffn_size=ffn_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout
        )

        # Attribute Decoder
        self.attribute_decoder = AttributeDecoder(
            hidden_size=hidden_size,
            output_dim=input_dim,
            decoder_hidden_size=decoder_hidden_size
        )

        # Structural Encoder
        self.structural_encoder = StructuralEncoder(
            input_dim=structural_dim,
            hidden_size=hidden_size,
            ffn_size=ffn_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout
        )

        # Structural Decoder
        self.structural_decoder = StructuralDecoder(
            hidden_size=hidden_size
        )

    @staticmethod
    def sample_mask_indices(num_nodes, mask_ratio, device):
        """Sample disjoint masked and visible node indices for a single step."""
        num_masked = max(1, min(num_nodes - 1, int(round(mask_ratio * num_nodes))))
        perm = torch.randperm(num_nodes, device=device)
        masked_idx = torch.sort(perm[:num_masked]).values
        visible_idx = torch.sort(perm[num_masked:]).values
        return masked_idx, visible_idx

    def forward(self, x, structural_features, adjacency, mask_indices=None):

        # Attribute branch (with optional LTK-AA)
        if self.ltk_aa is not None:
            x_attr, attr_scores, attr_mask, selected_indices = self.ltk_aa(x)
        else:
            x_attr = x
            attr_scores = None
            attr_mask = None
            selected_indices = None

        num_nodes = x.size(0)

        if mask_indices is not None and len(mask_indices) > 0:
            masked_idx = mask_indices.to(x.device).long()
            visible_mask = torch.ones(num_nodes, dtype=torch.bool, device=x.device)
            visible_mask[masked_idx] = False
            visible_idx = torch.nonzero(visible_mask, as_tuple=False).squeeze(1)

            # Encode ONLY visible nodes in both branches (prevents masked-node leakage)
            h_a_vis = self.attribute_encoder(x_attr[visible_idx])
            adj_vis = adjacency[visible_idx][:, visible_idx]
            h_s_vis = self.structural_encoder(
                structural_features[visible_idx],
                adj_vis
            )

            # Restore original node ordering and insert learnable mask tokens
            h_a = torch.empty(num_nodes, h_a_vis.size(1), device=x.device, dtype=h_a_vis.dtype)
            h_a[visible_idx] = h_a_vis
            h_a[masked_idx] = self.attr_mask_token.to(dtype=h_a_vis.dtype).expand(masked_idx.numel(), -1)

            h_s = torch.empty(num_nodes, h_s_vis.size(1), device=x.device, dtype=h_s_vis.dtype)
            h_s[visible_idx] = h_s_vis
            h_s[masked_idx] = self.struct_mask_token.to(dtype=h_s_vis.dtype).expand(masked_idx.numel(), -1)
        else:
            h_a = self.attribute_encoder(x_attr)
            h_s = self.structural_encoder(
                structural_features,
                adjacency
            )

        x_hat = self.attribute_decoder(h_a)

        # Reconstruct adjacency
        a_logits = self.structural_decoder(h_s)
        a_hat = torch.sigmoid(a_logits)

        outputs = {
            "h_a": h_a,
            "h_s": h_s,
            "x_hat": x_hat,
            "a_hat": a_hat,
            "a_logits": a_logits
        }
        if self.ltk_aa is not None:
            outputs["attr_scores"] = attr_scores
            outputs["attr_mask"] = attr_mask
            outputs["selected_indices"] = selected_indices
        return outputs
