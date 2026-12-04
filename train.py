#!/usr/bin/env python3
"""
Automatic DUNE + BUDDY baseline and one-factor-at-a-time (OAT) ablation runner.

Run from the ELPH_DUNE project root:
    python -u train.py

This runs:
  1. The default baseline.
  2. Every candidate value in PARAMETER_SWEEP, changing one parameter at a time.
  3. Validation-based checkpoint selection for each run.
  4. Test evaluation only after the best validation checkpoint is restored.
  5. Per-run configs, checkpoints, logs, metrics, aggregate CSVs and plots.

To run only the baseline:
    python -u train.py --mode baseline

To run fewer epochs for a smoke test:
    python -u train.py --epochs 2 --mode baseline

To use several seeds (multiplies the total number of trainings):
    python -u train.py --seeds 1 2 3

The baseline is intentionally frozen for all OAT comparisons. This script does
not silently update the baseline after each parameter sweep.
"""

import argparse
import copy
import csv
import itertools
import json
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from BUDDY.elph_dune import DUNEBUDDY
from data.bitcoin_alpha import (
    load_bitcoin_alpha_csv,
    build_buddy_structural_features,
)


# ---------------------------------------------------------------------------
# Authoritative baseline configuration
# ---------------------------------------------------------------------------

BASELINE = {
    "epochs": 500,
    "learning_rate": 0.0005,
    "weight_decay": 1e-5,
    "hidden_channels": 128,
    "dune_layers": 2,
    "taylor_terms": 2,
    "dune_dropout": 0.0,
    "max_hash_hops": 2,
    "minhash_num_perm": 128,
    "hll_p": 8,
    "feature_dropout": 0.5,
    "label_dropout": 0.5,
    "output_scale": 10.0,
    "use_feature": True,
    "add_normed_features": False,
    "use_zero_one": True,
    "floor_sf": True,
}

# Candidate values for each parameter. The baseline value is included in the
# comparison table via the baseline run and is not redundantly retrained for
# each parameter. Every candidate run changes exactly one parameter.
PARAMETER_SWEEP = {
    "learning_rate": [0.0001, 0.0003, 0.001, 0.002],
    "weight_decay": [0.0, 1e-6, 1e-4, 1e-3],
    "hidden_channels": [32, 64, 256],
    "dune_layers": [1, 3],
    "taylor_terms": [1, 4, 8],
    "dune_dropout": [0.1, 0.2, 0.3],
    "max_hash_hops": [1, 3],
    "minhash_num_perm": [64, 256],
    "hll_p": [6, 10, 12],
    "feature_dropout": [0.0, 0.2, 0.7],
    "label_dropout": [0.0, 0.2, 0.7],
    "output_scale": [5.0, 15.0],
    "use_feature": [False],
    "add_normed_features": [True],
    "use_zero_one": [False],
    "floor_sf": [False],
}

METRIC_NAMES = [
    "RMSE", "RMSE_normalized", "MAE", "MAE_normalized", "MSE",
    "PCC", "R2", "Macro_F1", "Micro_F1", "Binary_F1", "Accuracy",
    "Precision", "Recall", "AUROC",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Automatically run DUNE+BUDDY baseline and OAT ablations."
    )
    p.add_argument("--mode", choices=["all", "baseline"], default="all",
                   help="'all' runs baseline plus every OAT candidate (default).")
    p.add_argument("--csv-path", default="db/soc-sign-bitcoinalpha.csv")
    p.add_argument("--output-dir", default="experiments")
    p.add_argument("--experiment-name", default="dune_buddy_oat")
    p.add_argument("--epochs", type=int, default=BASELINE["epochs"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--patience", type=int, default=0,
                   help="0 disables early stopping; otherwise validation-RMSE patience.")
    p.add_argument("--device", default="auto")
    p.add_argument("--hash-batch-size", type=int, default=100000)
    p.add_argument("--train-ratio", type=float, default=0.80)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--train-context-ratio", type=float, default=0.80)
    p.add_argument("--max-runs", type=int, default=0,
                   help="Optional cap for debugging; 0 means no cap.")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return dev


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=str)


def safe_name(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).replace(".", "p").replace("-", "m")


def validate_config(cfg):
    if cfg["epochs"] < 1:
        raise ValueError("epochs must be >= 1")
    if cfg["learning_rate"] <= 0:
        raise ValueError("learning_rate must be > 0")
    if cfg["weight_decay"] < 0:
        raise ValueError("weight_decay must be >= 0")
    if cfg["hidden_channels"] < 1 or cfg["dune_layers"] < 1:
        raise ValueError("hidden_channels and dune_layers must be >= 1")
    if cfg["taylor_terms"] < 1:
        raise ValueError("taylor_terms must be >= 1")
    if cfg["max_hash_hops"] not in (1, 2, 3):
        raise ValueError("max_hash_hops must be one of 1, 2, 3")
    if cfg["minhash_num_perm"] < 1:
        raise ValueError("minhash_num_perm must be >= 1")
    if not 4 <= cfg["hll_p"] <= 16:
        raise ValueError("hll_p must be between 4 and 16")
    for key in ("dune_dropout", "feature_dropout", "label_dropout"):
        if not 0 <= cfg[key] < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    if cfg["output_scale"] <= 0:
        raise ValueError("output_scale must be > 0")


def model_arguments(cfg):
    # These names match the attributes read by BUDDY.__init__ in this project.
    from types import SimpleNamespace
    return SimpleNamespace(
        use_feature=cfg["use_feature"],
        label_dropout=cfg["label_dropout"],
        feature_dropout=cfg["feature_dropout"],
        propagate_embeddings=False,
        use_dune_embedding=True,
        add_normed_features=cfg["add_normed_features"],
        use_RA=False,
        sign_k=0,
        sign_dropout=0.0,
        hidden_channels=cfg["hidden_channels"],
        max_hash_hops=cfg["max_hash_hops"],
    )


def calculate_metrics(y_true, y_pred, output_scale):
    from sklearn.metrics import (
        accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
        precision_score, recall_score, r2_score, roc_auc_score,
    )

    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y.size == 0 or y.size != pred.size:
        raise ValueError("Metric arrays must be non-empty and equally sized.")

    # Predictions are already bounded by output_scale*tanh(raw score).
    true_binary = (y > 0).astype(np.int64)
    pred_binary = (pred > 0).astype(np.int64)
    rmse = float(np.sqrt(mean_squared_error(y, pred)))

    if np.std(y) == 0 or np.std(pred) == 0:
        pcc = 0.0
    else:
        pcc = float(np.corrcoef(y, pred)[0, 1])

    try:
        auc = float(roc_auc_score(true_binary, pred))
    except ValueError:
        auc = None

    return {
        "RMSE": rmse,
        "RMSE_normalized": rmse / output_scale,
        "MAE": float(mean_absolute_error(y, pred)),
        "MAE_normalized": float(mean_absolute_error(y, pred)) / output_scale,
        "MSE": float(mean_squared_error(y, pred)),
        "PCC": pcc,
        "R2": float(r2_score(y, pred)),
        "Macro_F1": float(f1_score(true_binary, pred_binary, average="macro",
                                   zero_division=0)),
        "Micro_F1": float(f1_score(true_binary, pred_binary, average="micro",
                                   zero_division=0)),
        "Binary_F1": float(f1_score(true_binary, pred_binary, average="binary",
                                    zero_division=0)),
        "Accuracy": float(accuracy_score(true_binary, pred_binary)),
        "Precision": float(precision_score(true_binary, pred_binary,
                                            zero_division=0)),
        "Recall": float(recall_score(true_binary, pred_binary,
                                     zero_division=0)),
        "AUROC": auc,
        "out_of_range_count": int(np.count_nonzero(
            (pred < -output_scale) | (pred > output_scale)
        )),
        "num_examples": int(y.size),
        "binary_definition": "positive if rating > 0; otherwise negative",
    }


def get_degrees(context_edge_index, num_nodes, device):
    src, dst = context_edge_index
    out_deg = torch.bincount(src, minlength=num_nodes).float()
    in_deg = torch.bincount(dst, minlength=num_nodes).float()
    return (in_deg + out_deg).to(device)


def forward_model(model, x, context_edges, query_edges, sf, degrees, cfg):
    src_deg = degrees[query_edges[0]]
    dst_deg = degrees[query_edges[1]]
    return model(
        x=x,
        edge_index=context_edges,
        edge_label_index=query_edges,
        sf=sf,
        src_degree=src_deg if cfg["add_normed_features"] else None,
        dst_degree=dst_deg if cfg["add_normed_features"] else None,
    ).view(-1)


@torch.no_grad()
def evaluate(model, x, context_edges, query_edges, sf, y, degrees, cfg):
    model.eval()
    raw = forward_model(model, x, context_edges, query_edges, sf, degrees, cfg)
    prediction = cfg["output_scale"] * torch.tanh(raw)
    metrics = calculate_metrics(y.detach().cpu().numpy(),
                                prediction.detach().cpu().numpy(),
                                cfg["output_scale"])
    return metrics, prediction.detach().cpu()


def run_single(args, cfg, seed, run_dir, logger):
    validate_config(cfg)
    seed_everything(seed)
    device = get_device(args.device)
    run_dir.mkdir(parents=True, exist_ok=False)

    cfg_saved = copy.deepcopy(cfg)
    cfg_saved.update({
        "seed": seed,
        "csv_path": str(Path(args.csv_path).resolve()),
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "train_context_ratio": args.train_context_ratio,
        "checkpoint_selection": "minimum validation RMSE",
        "output_transform": "output_scale * tanh(raw_score)",
    })
    write_json(run_dir / "config.json", cfg_saved)

    logger.info("RUN START | %s | seed=%d | device=%s", run_dir, seed, device)
    start_all = time.time()

    split = load_bitcoin_alpha_csv(
        csv_path=args.csv_path,
        seed=seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        train_context_ratio=args.train_context_ratio,
    )
    logger.info(
        "Graph: nodes=%d edges=%d context=%d train_targets=%d val=%d test=%d",
        split.num_nodes, split.num_edges, split.train_edge_index.size(1),
        split.train_edge_label_index.size(1),
        split.val_edge_label_index.size(1), split.test_edge_label_index.size(1),
    )

    feature_start = time.time()
    sf = build_buddy_structural_features(
        split,
        max_hash_hops=cfg["max_hash_hops"],
        minhash_num_perm=cfg["minhash_num_perm"],
        hll_p=cfg["hll_p"],
        use_zero_one=cfg["use_zero_one"],
        floor_sf=cfg["floor_sf"],
        batch_size=args.hash_batch_size,
    )

    x = split.x.to(device)
    context_edges = split.train_edge_index.to(device)
    train_edges = split.train_edge_label_index.to(device)
    val_edges = split.val_edge_label_index.to(device)
    test_edges = split.test_edge_label_index.to(device)
    sf_train = sf["train"].to(device)
    sf_val = sf["val"].to(device)
    sf_test = sf["test"].to(device)
    y_train = split.train_y.to(device)
    y_val = split.val_y.to(device)
    y_test = split.test_y.to(device)
    degrees = get_degrees(split.train_edge_index, split.num_nodes, device)
    logger.info("BUDDY structural feature preparation: %.2fs",
                time.time() - feature_start)

    model = DUNEBUDDY(
        args=model_arguments(cfg),
        num_node_features=x.size(1),
        num_dune_layers=cfg["dune_layers"],
        dune_dropout=cfg["dune_dropout"],
        taylor_terms=cfg["taylor_terms"],
        buddy_num_features=x.size(1),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []
    train_start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        raw = forward_model(model, x, context_edges, train_edges,
                            sf_train, degrees, cfg)
        pred = cfg["output_scale"] * torch.tanh(raw)
        loss = F.mse_loss(pred, y_train)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}")
        loss.backward()
        optimizer.step()

        val_metrics, _ = evaluate(
            model, x, context_edges, val_edges, sf_val, y_val, degrees, cfg
        )
        row = {
            "epoch": epoch,
            "train_MSE": float(loss.detach().cpu()),
            **{f"val_{k}": v for k, v in val_metrics.items()
               if isinstance(v, (int, float)) and v is not None},
        }
        history.append(row)

        improved = val_metrics["RMSE"] < best_val_rmse
        if improved:
            best_val_rmse = val_metrics["RMSE"]
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            torch.save({
                "epoch": best_epoch,
                "model_state_dict": best_state,
                "config": cfg_saved,
                "validation_RMSE": best_val_rmse,
            }, run_dir / "best_checkpoint.pt")
            no_improve = 0
        else:
            no_improve += 1

        logger.info(
            "%s | seed=%d | epoch=%d/%d | loss=%.6f | val RMSE=%.6f "
            "MAE=%.6f MacroF1=%.6f MicroF1=%.6f BinaryF1=%.6f Acc=%.6f%s",
            run_dir.name, seed, epoch, cfg["epochs"], row["train_MSE"],
            val_metrics["RMSE"], val_metrics["MAE"],
            val_metrics["Macro_F1"], val_metrics["Micro_F1"],
            val_metrics["Binary_F1"], val_metrics["Accuracy"],
            " *" if improved else "",
        )

        if args.patience > 0 and no_improve >= args.patience:
            logger.info("Early stop: patience reached at epoch %d", epoch)
            break

    if best_state is None:
        raise RuntimeError("No valid validation checkpoint was produced.")

    model.load_state_dict(best_state)
    final_val, val_prediction = evaluate(
        model, x, context_edges, val_edges, sf_val, y_val, degrees, cfg
    )
    final_test, test_prediction = evaluate(
        model, x, context_edges, test_edges, sf_test, y_test, degrees, cfg
    )

    with (run_dir / "training_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Preserve predictions to make later auditing possible.
    np.savez_compressed(
        run_dir / "predictions.npz",
        validation_y=y_val.detach().cpu().numpy(),
        validation_prediction=val_prediction.numpy(),
        test_y=y_test.detach().cpu().numpy(),
        test_prediction=test_prediction.numpy(),
    )

    result = {
        "run_name": run_dir.name,
        "parameter": cfg_saved.get("ablation_parameter", "baseline"),
        "parameter_value": cfg_saved.get("ablation_value", "baseline"),
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_RMSE": best_val_rmse,
        "validation": final_val,
        "test": final_test,
        "seconds": time.time() - start_all,
    }
    write_json(run_dir / "metrics.json", result)
    logger.info("RUN COMPLETE | %s | best epoch=%d | val RMSE=%.6f | "
                "test RMSE=%.6f | test Macro-F1=%.6f",
                run_dir.name, best_epoch, final_val["RMSE"],
                final_test["RMSE"], final_test["Macro_F1"])
    return result


def make_run_specs(args):
    base = copy.deepcopy(BASELINE)
    base["epochs"] = args.epochs
    specs = [("baseline", base, "baseline", "baseline")]

    if args.mode == "baseline":
        return specs

    for parameter, candidates in PARAMETER_SWEEP.items():
        baseline_value = base[parameter]
        for candidate in candidates:
            if candidate == baseline_value:
                continue
            cfg = copy.deepcopy(base)
            cfg[parameter] = candidate
            run_name = f"{parameter}__{safe_name(candidate)}"
            cfg["ablation_parameter"] = parameter
            cfg["ablation_value"] = candidate
            specs.append((run_name, cfg, parameter, candidate))
    return specs


def flatten_result(result):
    row = {
        "run_name": result["run_name"],
        "parameter": result["parameter"],
        "parameter_value": result["parameter_value"],
        "seed": result["seed"],
        "best_epoch": result["best_epoch"],
        "best_validation_RMSE": result["best_validation_RMSE"],
    }
    for split in ("validation", "test"):
        for metric in METRIC_NAMES:
            row[f"{split}_{metric}"] = result[split].get(metric)
    return row


def write_sweep_tables(results, root):
    rows = [flatten_result(r) for r in results]
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / "all_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # For each parameter, include baseline and its tested values. This table
    # is convenient for plotting and for checking the one-factor design.
    for parameter in PARAMETER_SWEEP:
        subset = [r for r in rows if r["parameter"] in ("baseline", parameter)]
        if subset:
            with (root / f"{parameter}_comparison.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(subset)


def make_plots(results, root):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logging.getLogger("OAT").warning("Plotting unavailable: %s", exc)
        return

    for parameter in PARAMETER_SWEEP:
        selected = [r for r in results if r["parameter"] in ("baseline", parameter)]
        if len(selected) < 2:
            continue

        base_value = BASELINE[parameter]
        # Group seed results by parameter value, then plot mean +/- std.
        grouped = {}
        for result in selected:
            xval = base_value if result["parameter"] == "baseline" else result["parameter_value"]
            key = (type(xval).__name__, str(xval))
            grouped.setdefault(key, {"x": xval, "results": []})["results"].append(result)

        points = sorted(grouped.values(), key=lambda item: float(item["x"]))
        for split in ("validation", "test"):
            for metric in METRIC_NAMES:
                xs, means, stds = [], [], []
                for point in points:
                    values = [
                        r[split].get(metric)
                        for r in point["results"]
                        if r[split].get(metric) is not None
                        and np.isfinite(r[split].get(metric))
                    ]
                    if not values:
                        continue
                    xs.append(float(point["x"]))
                    means.append(float(np.mean(values)))
                    stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
                if len(xs) < 2:
                    continue
                fig, ax = plt.subplots(figsize=(7.2, 4.6))
                ax.errorbar(xs, means, yerr=stds, marker="o", capsize=3)
                ax.axvline(float(base_value), linestyle="--", linewidth=1,
                           label="Baseline value")
                ax.set_xlabel(parameter)
                ax.set_ylabel(metric)
                ax.set_title(f"{split.title()} {metric} vs {parameter}")
                ax.grid(True, alpha=0.25)
                ax.legend()
                fig.tight_layout()
                plot_dir = root / "plots" / parameter
                plot_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{split}_{metric}"
                fig.savefig(plot_dir / f"{filename}.png", dpi=300)
                fig.savefig(plot_dir / f"{filename}.pdf")
                plt.close(fig)


def write_report(results, root, specs, seeds):
    lines = [
        "# DUNE + BUDDY Automatic OAT Ablation Report",
        "",
        "## Protocol",
        "",
        "- Baseline values are frozen for all one-factor-at-a-time comparisons.",
        "- Each ablation changes exactly one parameter from the baseline.",
        "- Checkpoints are selected using validation RMSE.",
        "- Test metrics are computed only after restoring the best validation checkpoint.",
        "- Binary classification uses rating > 0 as positive and rating <= 0 as negative.",
        f"- Seeds: {seeds}",
        f"- Configurations scheduled: {len(specs)}",
        f"- Completed runs: {len(results)}",
        "",
        "## Baseline configuration",
        "",
        "```json",
        json.dumps({k: v for k, v in BASELINE.items()}, indent=2),
        "```",
        "",
        "## Best validation-RMSE result per parameter",
        "",
        "| Parameter | Value | Validation RMSE | Test RMSE | Test Macro-F1 | Test Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    params = ["baseline"] + list(PARAMETER_SWEEP.keys())
    for parameter in params:
        candidates = [r for r in results if r["parameter"] == parameter]
        if not candidates:
            continue
        grouped = {}
        for result in candidates:
            key = str(result["parameter_value"])
            grouped.setdefault(key, []).append(result)
        summaries = []
        for value, group in grouped.items():
            summaries.append((
                float(np.mean([r["validation"]["RMSE"] for r in group])),
                value,
                float(np.mean([r["test"]["RMSE"] for r in group])),
                float(np.mean([r["test"]["Macro_F1"] for r in group])),
                float(np.mean([r["test"]["Accuracy"] for r in group])),
            ))
        best = min(summaries, key=lambda item: item[0])
        lines.append(
            f"| {parameter} | {best[1]} | {best[0]:.6f} | "
            f"{best[2]:.6f} | {best[3]:.6f} | {best[4]:.6f} |"
        )

    lines += [
        "",
        "## Run inventory",
        "",
        "See `all_results.csv`, each run's `config.json`, `metrics.json`, "
        "`training_history.csv`, checkpoint, and `run.log` for the complete record.",
        "",
        "## Interpretation note",
        "",
        "This is an OAT sensitivity study around the declared baseline. The best "
        "value for each parameter is not a jointly optimized configuration; "
        "interactions between parameters require a separate follow-up design. "
        "Do not claim a causal effect beyond the tested split, seeds, and values.",
        "",
    ]
    (root / "ABLATION_STUDY_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide one or more unique seeds.")

    specs = make_run_specs(args)
    total_runs = len(specs) * len(args.seeds)
    if args.max_runs > 0:
        specs = specs[:args.max_runs]
        total_runs = len(specs) * len(args.seeds)

    root = Path(args.output_dir) / (
        f"{args.experiment_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    root.mkdir(parents=True, exist_ok=False)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(root / "master.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    logger = logging.getLogger("OAT")

    write_json(root / "baseline_config.json", BASELINE)
    write_json(root / "sweep_definition.json", {
        "mode": args.mode,
        "baseline": BASELINE,
        "parameter_sweep": PARAMETER_SWEEP,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "scheduled_configurations": len(specs),
        "scheduled_trainings": total_runs,
        "selection": "minimum validation RMSE",
    })

    logger.info("Automatic OAT study starting.")
    logger.info("Mode=%s | configs=%d | seeds=%s | total trainings=%d",
                args.mode, len(specs), args.seeds, total_runs)
    logger.info("Output: %s", root.resolve())
    logger.info("Estimated training workload: %d runs x up to %d epochs.",
                total_runs, args.epochs)

    results = []
    failures = []
    for index, (run_name, cfg, parameter, value) in enumerate(specs, start=1):
        for seed in args.seeds:
            run_dir = root / parameter / run_name / f"seed_{seed}"
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            logger.info("STUDY PROGRESS: configuration %d/%d, seed=%d",
                        index, len(specs), seed)
            try:
                cfg_run = copy.deepcopy(cfg)
                cfg_run["ablation_parameter"] = parameter
                cfg_run["ablation_value"] = value
                result = run_single(args, cfg_run, seed, run_dir, logger)
                results.append(result)
                write_sweep_tables(results, root)
            except Exception as exc:
                logger.exception("FAILED: %s seed=%d: %s", run_name, seed, exc)
                failures.append({
                    "run_name": run_name,
                    "parameter": parameter,
                    "value": value,
                    "seed": seed,
                    "error": repr(exc),
                })
                write_json(root / "failures.json", failures)
                # Continue with other configurations so one incompatible
                # candidate does not erase the rest of the study.
                continue

    write_sweep_tables(results, root)
    make_plots(results, root)
    write_report(results, root, specs, args.seeds)
    write_json(root / "failures.json", failures)

    logger.info("Study finished: %d successful runs, %d failures.",
                len(results), len(failures))
    logger.info("Study outputs: %s", root.resolve())
    if failures:
        logger.warning("Inspect failures.json and master.log for failed configurations.")


if __name__ == "__main__":
    main()
