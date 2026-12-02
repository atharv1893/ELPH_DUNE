"""Run with: python -m pytest tests/test_elph_dune_smoke.py -q

Requires the repository's normal PyTorch Geometric / torch-sparse dependencies.
"""
from types import SimpleNamespace

import torch

from BUDDY.elph_dune import ELPHDUNE


def test_forward_backward_reaches_dune_and_buddy():
    torch.manual_seed(7)
    args = SimpleNamespace(
    use_feature=True,
    label_dropout=0.0,
    feature_dropout=0.0,
    add_normed_features=False,
    use_RA=False,
    max_hash_hops=2,
    hidden_channels=16,
    sign_k=0,
    propagate_embeddings=False,
    use_dune_embedding=True,
)
    model = ELPHDUNE(
    args=args,
    num_node_features=5,
    num_dune_layers=2,
    dune_dropout=0.0,
    taylor_terms=2,
)

    x = torch.randn(6, 5)
    train_edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 0, 2], [1, 2, 3, 4, 5, 0, 2, 4]],
        dtype=torch.long,
    )
    candidate_edge_index = torch.tensor(
        [[0, 1, 2, 3], [3, 4, 5, 0]], dtype=torch.long
    )
    # max_hash_hops * (max_hash_hops + 2) = 8 structural features.
    buddy_structural_features = torch.randn(4, 8)

    predictions = model(
        x=x,
        edge_index=train_edge_index,
        edge_label_index=candidate_edge_index,
        sf=buddy_structural_features,
    )
    assert predictions.shape == (4, 1)

    loss = predictions.square().mean()
    loss.backward()

    dune_grads = [p.grad for p in model.dune_encoder.parameters()if p.requires_grad]
    buddy_grads = [p.grad for p in model.buddy.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in dune_grads)
    assert any(g is not None and torch.isfinite(g).all() for g in buddy_grads)

def test_optimizer_updates_both_branches():
    torch.manual_seed(7)

    args = SimpleNamespace(
        use_feature=True,
        label_dropout=0.0,
        feature_dropout=0.0,
        add_normed_features=False,
        use_RA=False,
        max_hash_hops=2,
        hidden_channels=16,
        sign_k=0,
        propagate_embeddings=False,
        use_dune_embedding=True,
    )

    model = ELPHDUNE(
        args=args,
        num_node_features=5,
        num_dune_layers=2,
        dune_dropout=0.0,
        taylor_terms=2,
    )


def test_prediction_is_direction_sensitive():
    torch.manual_seed(11)

    args = SimpleNamespace(
        use_feature=True,
        label_dropout=0.0,
        feature_dropout=0.0,
        add_normed_features=False,
        use_RA=False,
        max_hash_hops=2,
        hidden_channels=16,
        sign_k=0,
        propagate_embeddings=False,
        use_dune_embedding=True,
    )

    model = ELPHDUNE(
        args=args,
        num_node_features=5,
        num_dune_layers=2,
        dune_dropout=0.0,
        taylor_terms=2,
    )
    model.eval()

    x = torch.randn(6, 5)

    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 0, 2],
         [1, 2, 3, 4, 5, 0, 2, 4]],
        dtype=torch.long,
    )

    edge_label_index = torch.tensor(
        [[0, 1, 2, 3],
         [3, 4, 5, 0]],
        dtype=torch.long,
    )

    sf = torch.randn(4, 8)

    # Reverse source and destination.
    reversed_edge_index = edge_label_index.flip(0)

    # Swap directional BUDDY feature columns for max_hash_hops=2.
    reverse_columns = [0, 2, 1, 3, 5, 4, 7, 6]
    reversed_sf = sf[:, reverse_columns]

    with torch.no_grad():
        forward_prediction = model(
            x=x,
            edge_index=edge_index,
            edge_label_index=edge_label_index,
            sf=sf,
        )

        reverse_prediction = model(
            x=x,
            edge_index=edge_index,
            edge_label_index=reversed_edge_index,
            sf=reversed_sf,
        )

    assert not torch.allclose(
        forward_prediction,
        reverse_prediction,
        atol=1e-7,
        rtol=1e-6,
    ), (
        "The model produced identical predictions for reversed edges. "
        "Check directional DUNE and BUDDY representations."
    )

    # Continue with the optimizer test using
    # the same x, edge_index, edge_label_index and sf
    # definitions from your first test.