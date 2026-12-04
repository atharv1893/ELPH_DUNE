import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from data.bitcoin_alpha import (
    load_bitcoin_alpha_csv,
    build_buddy_structural_features,
)
from BUDDY.elph_dune import DUNEBUDDY


# ============================================================
# 1. Reusable experiment configuration
# ============================================================

import argparse

CSV_PATH_DEFAULT = (
    "../db/"
    "soc-sign-bitcoinalpha.csv"
)
OUTPUT_SCALE = 10.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reusable DUNE + BUDDY Bitcoin Alpha experiment runner"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", "--learning-rate", dest="learning_rate",
                        type=float, default=0.0005)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden", "--hidden-channels", dest="hidden_channels",
                        type=int, default=128)
    parser.add_argument("--dune-layers", type=int, default=2)
    parser.add_argument("--taylor-terms", type=int, default=2)
    parser.add_argument("--dune-dropout", type=float, default=0.0)
    parser.add_argument("--max-hash-hops", type=int, default=2)
    parser.add_argument("--minhash-num-perm", type=int, default=128)
    parser.add_argument("--hll-p", type=int, default=8)
    parser.add_argument("--feature-dropout", type=float, default=0.5)
    parser.add_argument("--label-dropout", type=float, default=0.5)
    parser.add_argument("--csv-path", type=str, default=CSV_PATH_DEFAULT)
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Optional explicit output directory. By default, a directory "
             "is created under results/ for this seed and epoch count."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow an existing output directory to be reused."
    )
    return parser.parse_args()


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Metrics
# ============================================================

def calculate_metrics(predictions, targets):
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)

    if predictions.shape != targets.shape:
        raise ValueError(
            f"Prediction/target mismatch: "
            f"{predictions.shape} vs {targets.shape}"
        )

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain NaN or Inf")

    if not np.isfinite(targets).all():
        raise ValueError("Targets contain NaN or Inf")

    errors = predictions - targets

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))

    if np.std(predictions) > 0 and np.std(targets) > 0:
        pcc = float(np.corrcoef(predictions, targets)[0, 1])
    else:
        pcc = None

    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((targets - np.mean(targets)) ** 2))

    r2 = (
        float(1.0 - ss_res / ss_tot)
        if ss_tot > 0 else None
    )

    # Bitcoin Alpha ratings are signed: values above zero are positive
    # links and values at or below zero are negative links.
    binary_predictions = predictions > 0
    binary_targets = targets > 0
    accuracy = (
        float(np.mean(binary_predictions == binary_targets))
        if binary_predictions.size > 0 else 0.0
    )

    def f1_for_binary(binary_true, binary_pred):
        tp = int(np.sum(binary_true & binary_pred))
        fp = int(np.sum(~binary_true & binary_pred))
        fn = int(np.sum(binary_true & ~binary_pred))
        denominator = 2 * tp + fp + fn
        return float(2 * tp / denominator) if denominator > 0 else 0.0

    binary_f1 = f1_for_binary(binary_targets, binary_predictions)

    macro_f1 = float(np.mean([
        f1_for_binary(
            binary_targets == label,
            binary_predictions == label,
        )
        for label in (False, True)
    ]))

    total_tp = 0
    total_fp = 0
    total_fn = 0
    for label in (False, True):
        true_label = binary_targets == label
        pred_label = binary_predictions == label
        total_tp += int(np.sum(true_label & pred_label))
        total_fp += int(np.sum(~true_label & pred_label))
        total_fn += int(np.sum(true_label & ~pred_label))

    micro_denominator = 2 * total_tp + total_fp + total_fn
    micro_f1 = (
        float(2 * total_tp / micro_denominator)
        if micro_denominator > 0 else 0.0
    )

    return {
        "RMSE": rmse,
        "RMSE_normalized": rmse / OUTPUT_SCALE,
        "MAE": mae,
        "MAE_normalized": mae / OUTPUT_SCALE,
        "PCC": pcc,
        "R2": r2,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Micro_F1": micro_f1,
        "Binary_F1": binary_f1,
    }


# ============================================================
# 4. Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, x, context_edges, candidate_edges, sf, targets):
    model.eval()

    raw_predictions = model(
        x=x,
        edge_index=context_edges,
        edge_label_index=candidate_edges,
        sf=sf,
    ).reshape(-1)

    predictions = OUTPUT_SCALE * torch.tanh(raw_predictions)

    metrics = calculate_metrics(
        predictions.detach().cpu().numpy(),
        targets.detach().cpu().numpy(),
    )

    return metrics


# ============================================================
# 5. Main training procedure
# ============================================================

def main(args):
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("DUNE + BUDDY | BITCOIN ALPHA")
    print("=" * 65)
    print("Device:", device)

    output_dir = args.output_dir or Path(
        f"results/dune_buddy_seed{args.seed}_{args.epochs}ep_{args.hidden_channels}hidden_{args.dropout}dropout_{args.learning_rate}lr_{args.weight_decay}wd"
    )
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory already contains a run: {output_dir}. "
            "Choose another --output-dir or pass --overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Seed:", args.seed)
    print("Epochs:", args.epochs)
    print("Learning rate:", args.learning_rate)
    print("Output directory:", output_dir)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # Load audited split
    # --------------------------------------------------------

    print("\nLoading Bitcoin Alpha dataset...")

    split = load_bitcoin_alpha_csv(
        args.csv_path,
        seed=args.seed,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        train_context_ratio=0.8,
    )

    print("Building BUDDY structural features...")

    structural_features = build_buddy_structural_features(
        split,
        max_hash_hops=args.max_hash_hops,
        minhash_num_perm=args.minhash_num_perm,
        hll_p=args.hll_p,
    )

    # --------------------------------------------------------
    # Move tensors to device
    # --------------------------------------------------------

    x = split.x.to(device=device, dtype=torch.float32)

    # Context graph ONLY: never add validation/test targets.
    context_edges = split.train_edge_index.to(
        device=device, dtype=torch.long
    )

    train_edges = split.train_edge_label_index.to(
        device=device, dtype=torch.long
    )
    val_edges = split.val_edge_label_index.to(
        device=device, dtype=torch.long
    )
    test_edges = split.test_edge_label_index.to(
        device=device, dtype=torch.long
    )

    train_y = split.train_y.to(device=device, dtype=torch.float32)
    val_y = split.val_y.to(device=device, dtype=torch.float32)
    test_y = split.test_y.to(device=device, dtype=torch.float32)

    train_sf = structural_features["train"].to(
        device=device, dtype=torch.float32
    )
    val_sf = structural_features["val"].to(
        device=device, dtype=torch.float32
    )
    test_sf = structural_features["test"].to(
        device=device, dtype=torch.float32
    )

    # --------------------------------------------------------
    # Basic data validation
    # --------------------------------------------------------

    assert x.ndim == 2 and x.size(0) > 0
    assert context_edges.shape[0] == 2
    assert train_edges.shape[0] == 2
    assert val_edges.shape[0] == 2
    assert test_edges.shape[0] == 2

    assert train_sf.shape == (train_y.numel(), 8)
    assert val_sf.shape == (val_y.numel(), 8)
    assert test_sf.shape == (test_y.numel(), 8)

    assert train_edges.size(1) == train_y.numel()
    assert val_edges.size(1) == val_y.numel()
    assert test_edges.size(1) == test_y.numel()

    for name, tensor in {
        "x": x,
        "train_y": train_y,
        "val_y": val_y,
        "test_y": test_y,
        "train_sf": train_sf,
        "val_sf": val_sf,
        "test_sf": test_sf,
    }.items():
        assert torch.isfinite(tensor).all(), (
            f"{name} contains NaN or Inf"
        )

    print("\n--- DATA SUMMARY ---")
    print("Nodes:", x.size(0))
    print("Node feature dimension:", x.size(1))
    print("Context edges:", context_edges.size(1))
    print("Training targets:", train_edges.size(1))
    print("Validation targets:", val_edges.size(1))
    print("Test targets:", test_edges.size(1))
    print("Structural feature dimension:", train_sf.size(1))

    # --------------------------------------------------------
    # Model configuration
    # --------------------------------------------------------

    args = SimpleNamespace(
        use_feature=True,
        feature_dropout=args.feature_dropout,
        label_dropout=args.label_dropout,

        max_hash_hops=args.max_hash_hops,
        minhash_num_perm=args.minhash_num_perm,
        hll_p=args.hll_p,

        hidden_channels=args.hidden_channels,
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
        num_dune_layers=args.dune_layers,
        dune_dropout=args.dune_dropout,
        taylor_terms=args.taylor_terms,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # --------------------------------------------------------
    # Save experiment configuration
    # --------------------------------------------------------

    config = {
        "model": "DUNE+BUDDY",
        "dataset": "Bitcoin Alpha",
        "seed": args.seed,
        "split_protocol": "unordered-pair-disjoint",
        "train_context_ratio": 0.8,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "hidden_channels": args.hidden_channels,
        "dune_layers": args.dune_layers,
        "taylor_terms": args.taylor_terms,
        "dune_dropout": args.dune_dropout,
        "max_hash_hops": args.max_hash_hops,
        "minhash_num_perm": args.minhash_num_perm,
        "hll_p": args.hll_p,
        "feature_dropout": args.feature_dropout,
        "label_dropout": args.label_dropout,
        "output_activation": "10*tanh(raw_score)",
        "optimizer": "Adam",
        "loss": "MSE",
        "device": str(device),
        "num_nodes": int(x.size(0)),
        "context_edges": int(context_edges.size(1)),
        "train_targets": int(train_y.numel()),
        "val_targets": int(val_y.numel()),
        "test_targets": int(test_y.numel()),
        "node_feature_dim": int(x.size(1)),
        "structural_feature_dim": int(train_sf.size(1)),
    }

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_val_rmse = float("inf")
    best_epoch = None
    history = []

    checkpoint_path = output_dir / "best_model.pt"

    print("\nStarting training...")
    print("-" * 65)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        raw_predictions = model(
            x=x,
            edge_index=context_edges,
            edge_label_index=train_edges,
            sf=train_sf,
        ).reshape(-1)

        predictions = OUTPUT_SCALE * torch.tanh(raw_predictions)

        if predictions.shape != train_y.shape:
            raise RuntimeError("Training prediction shape mismatch")

        if not torch.isfinite(predictions).all():
            raise RuntimeError(
                f"Non-finite predictions at epoch {epoch}"
            )

        train_loss = F.mse_loss(predictions, train_y)

        if not torch.isfinite(train_loss):
            raise RuntimeError(
                f"Non-finite training loss at epoch {epoch}"
            )

        train_loss.backward()

        # Detect invalid gradients before updating parameters.
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                if not torch.isfinite(parameter.grad).all():
                    raise RuntimeError(
                        f"Non-finite gradient: {name}, epoch {epoch}"
                    )

        optimizer.step()

        # Validation is performed in evaluation mode.
        val_metrics = evaluate(
            model,
            x,
            context_edges,
            val_edges,
            val_sf,
            val_y,
        )

        val_rmse = val_metrics["RMSE"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": float(train_loss.item()),
            "val": val_metrics,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train MSE: {train_loss.item():.6f} | "
            f"Val RMSE: {val_rmse:.6f} | "
            f"Val MAE: {val_metrics['MAE']:.6f} | "
            f"Val Accuracy: {val_metrics['Accuracy']:.6f} | "
            f"Val PCC: {val_metrics['PCC']}"
        )

        # Save the best validation checkpoint.
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_rmse": best_val_rmse,
                    "config": config,
                },
                checkpoint_path,
            )

    # --------------------------------------------------------
    # Restore best checkpoint
    # --------------------------------------------------------

    if best_epoch is None:
        raise RuntimeError("No valid checkpoint was produced")

    print("\nRestoring best checkpoint from epoch", best_epoch)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    # --------------------------------------------------------
    # Final evaluation
    # --------------------------------------------------------

    print("\nEvaluating best checkpoint...")

    best_val_metrics = evaluate(
        model, x, context_edges, val_edges, val_sf, val_y
    )

    # Test set is evaluated only after checkpoint selection.
    test_metrics = evaluate(
        model, x, context_edges, test_edges, test_sf, test_y
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    results = {
        "config": config,
        "best_epoch": best_epoch,
        "best_validation_rmse": best_val_rmse,
        "best_validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "training_history": history,
    }

    metrics_path = output_dir / "metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("\n" + "=" * 65)
    print("FINAL RESULTS — BEST VALIDATION CHECKPOINT")
    print("=" * 65)

    print("Best epoch:", best_epoch)

    print("\nValidation:")
    for name, value in best_val_metrics.items():
        print(f"{name}: {value}")

    print("\nTest:")
    for name, value in test_metrics.items():
        print(f"{name}: {value}")

    print("\nSaved files:")
    print("Checkpoint:", checkpoint_path)
    print("Metrics:", metrics_path)

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main(parse_args())
