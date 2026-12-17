import torch
from src.losses.reconstruction_loss import DualReconstructionLoss
from src.models.dual_transformer import DualTransformer


def test_node_masking_invariants():
    torch.manual_seed(42)
    num_nodes = 20
    sf_dim = 5

    # Test compatibility across all dataset feature dimensions: Books (21), Disney (28), Reddit (64)
    for feat_dim in [21, 28, 64]:
        model = DualTransformer(input_dim=feat_dim, structural_dim=sf_dim, hidden_size=32, ffn_size=64, num_heads=4, num_layers=2)
        x = torch.randn(num_nodes, feat_dim)
        sf = torch.randn(num_nodes, sf_dim)
        adj = torch.randint(0, 2, (num_nodes, num_nodes)).float()
        adj = ((adj + adj.T) > 0).float()
        adj.fill_diagonal_(0.0)

        # Verify mask tokens are learnable and non-zero
        assert model.attr_mask_token.requires_grad
        assert model.struct_mask_token.requires_grad
        assert torch.count_nonzero(model.attr_mask_token).item() > 0
        assert torch.count_nonzero(model.struct_mask_token).item() > 0

        # Verify all three masking ratios
        for ratio in [0.30, 0.50, 0.70]:
            masked_idx, visible_idx = DualTransformer.sample_mask_indices(num_nodes, ratio, x.device)
            expected_k = max(1, min(num_nodes - 1, int(round(ratio * num_nodes))))
            assert len(masked_idx) == expected_k
            assert len(visible_idx) == num_nodes - expected_k
            assert len(set(masked_idx.tolist()) & set(visible_idx.tolist())) == 0

            # Capture encoder input shapes via forward hooks to verify masked nodes are excluded
            enc_shapes = {}
            def attr_hook(m, inp, out):
                enc_shapes["attr"] = inp[0].shape
            def struct_hook(m, inp, out):
                enc_shapes["struct"] = (inp[0].shape, inp[1].shape)

            h1 = model.attribute_encoder.register_forward_hook(attr_hook)
            h2 = model.structural_encoder.register_forward_hook(struct_hook)

            outputs = model(x, sf, adj, mask_indices=masked_idx)
            h1.remove()
            h2.remove()

            assert enc_shapes["attr"] == (len(visible_idx), feat_dim)
            assert enc_shapes["struct"][0] == (len(visible_idx), sf_dim)
            assert enc_shapes["struct"][1] == (len(visible_idx), len(visible_idx))

            # Verify node ordering restored & mask tokens inserted at masked positions
            assert outputs["h_a"].shape == (num_nodes, 32)
            assert outputs["h_s"].shape == (num_nodes, 32)
            assert torch.allclose(outputs["h_a"][masked_idx], model.attr_mask_token.expand(len(masked_idx), -1))
            assert torch.allclose(outputs["h_s"][masked_idx], model.struct_mask_token.expand(len(masked_idx), -1))
            assert outputs["x_hat"].shape == (num_nodes, feat_dim)
            assert outputs["a_logits"].shape == (num_nodes, num_nodes)
            assert outputs["a_hat"].shape == (num_nodes, num_nodes)

            # Verify masked-only loss and gradient flow
            criterion = DualReconstructionLoss(alpha=0.5)
            model.zero_grad()
            losses = criterion(x, outputs["x_hat"], adj, outputs["a_logits"], mask_indices=masked_idx)
            losses["total_loss"].backward()

            assert model.attr_mask_token.grad is not None and torch.isfinite(model.attr_mask_token.grad).all()
            assert model.struct_mask_token.grad is not None and torch.isfinite(model.struct_mask_token.grad).all()
            assert any(p.grad is not None for p in model.attribute_encoder.parameters())
            assert any(p.grad is not None for p in model.structural_encoder.parameters())

        # Verify unmasked baseline & inference use all nodes
        model.eval()
        with torch.no_grad():
            out_eval = model(x, sf, adj, mask_indices=None)
            assert out_eval["x_hat"].shape == (num_nodes, feat_dim)
            assert out_eval["a_hat"].shape == (num_nodes, num_nodes)

    print("ALL NODE MASKING INVARIANT CHECKS PASSED!")


if __name__ == "__main__":
    test_node_masking_invariants()
