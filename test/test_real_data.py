import random
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np
import torch
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.bitcoin_alpha import (
    load_bitcoin_alpha_csv,
    build_buddy_structural_features,
)

from BUDDY.elph_dune import DUNEBUDDY


def main():
    # ---------------------------------------------------------
    # 1. Reproducibility and device
    # ---------------------------------------------------------
    seed = 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ---------------------------------------------------------
    # 2. Load the audited Bitcoin Alpha split
    # ---------------------------------------------------------
    csv_path = (
        "/home/atharv/Bitcon_OTC_Code/db/"
        "soc-sign-bitcoinalpha.csv"
    )

    split = load_bitcoin_alpha_csv(csv_path, seed=seed)

    structural_features = build_buddy_structural_features(
        split,
        max_hash_hops=2,
    )

    x = split.x.to(device)
    context_edges = split.train_edge_index.to(device)
    train_edges = split.train_edge_label_index.to(device)
    train_y = split.train_y.to(device)

    train_sf = structural_features["train"].to(
        device=device, dtype=torch.float32
    )

    print("\n--- DATA ---")
    print("Node features:", tuple(x.shape))
    print("Context edges:", tuple(context_edges.shape))
    print("Training candidates:", tuple(train_edges.shape))
    print("Training labels:", tuple(train_y.shape))
    print("Training structural features:", tuple(train_sf.shape))

    # ---------------------------------------------------------
    # 3. Configure BUDDY + DUNE
    # ---------------------------------------------------------
    args = SimpleNamespace(
        use_feature=True,
        feature_dropout=0.5,
        label_dropout=0.5,
        max_hash_hops=2,
        minhash_num_perm=128,
        hll_p=8,
        hidden_channels=128,
        feature_prop=None,
        propagate_embeddings=False,
        sign_k=0,
        sign_dropout=0.0,
        add_normed_features=False,
        use_RA=False,
        use_dune_embedding=True,
    )

    model = DUNEBUDDY(
        args=args,
        num_node_features=x.size(1),
        num_dune_layers=2,
        dune_dropout=0.0,
        taylor_terms=2,
    ).to(device)

    # ---------------------------------------------------------
    # 4. Forward pass
    # ---------------------------------------------------------
    model.train()

    predictions = model(
        x=x,
        edge_index=context_edges,
        edge_label_index=train_edges,
        sf=train_sf,
    )

    predictions = predictions.reshape(-1)

    print("\n--- FORWARD PASS ---")
    print("Prediction shape:", tuple(predictions.shape))
    print("Prediction range:",
          predictions.min().item(), predictions.max().item())

    assert predictions.shape == train_y.shape, (
        f"Expected {tuple(train_y.shape)}, "
        f"got {tuple(predictions.shape)}"
    )
    assert torch.isfinite(predictions).all(), (
        "Predictions contain NaN or Inf"
    )

    print("Forward pass: PASSED")

    # ---------------------------------------------------------
    # 5. Backward pass
    # ---------------------------------------------------------
    loss = torch.nn.functional.mse_loss(predictions, train_y)

    model.zero_grad(set_to_none=True)
    loss.backward()

    def gradient_report(module, name):
        params_with_grad = [
            p for p in module.parameters()
            if p.requires_grad and p.grad is not None
        ]

        nonzero_grads = [
            p for p in params_with_grad
            if torch.isfinite(p.grad).all()
            and p.grad.abs().sum().item() > 0
        ]

        print(
            f"{name}: {len(nonzero_grads)} / "
            f"{sum(p.requires_grad for p in module.parameters())} "
            "parameters have nonzero finite gradients"
        )

        assert params_with_grad, f"{name} has no gradients"
        assert len(nonzero_grads) > 0, (
            f"{name} has no nonzero finite gradients"
        )

    print("\n--- BACKWARD PASS ---")
    print("MSE loss:", loss.item())

    gradient_report(model.dune_encoder, "DUNE")
    gradient_report(model.buddy, "BUDDY")

    print("Backward pass: PASSED")

    # ---------------------------------------------------------
    # 6. Optimizer update
    # ---------------------------------------------------------
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0005,
        weight_decay=1e-5,
    )

    parameter_to_check = next(
        p for p in model.dune_encoder.parameters()
        if p.requires_grad and p.grad is not None
    )
    before = parameter_to_check.detach().clone()

    optimizer.step()

    after = parameter_to_check.detach()
    changed = not torch.equal(before, after)

    assert changed, "Optimizer did not update the checked DUNE parameter"

    print("\n--- OPTIMIZER ---")
    print("DUNE parameter updated:", changed)
    print("Optimizer update: PASSED")

    print("\n===================================")
    print("REAL-DATA DUNE + BUDDY TEST PASSED")
    print("===================================")


if __name__ == "__main__":
    main()
