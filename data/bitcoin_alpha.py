"""Leakage-aware Bitcoin Alpha split and BUDDY sketch preparation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch


@dataclass
class BitcoinAlphaSplit:
    x: torch.Tensor
    train_edge_index: torch.Tensor
    train_edge_label_index: torch.Tensor
    train_y: torch.Tensor
    val_edge_label_index: torch.Tensor
    val_y: torch.Tensor
    test_edge_label_index: torch.Tensor
    test_y: torch.Tensor
    node_to_id: dict
    id_to_node: list
    num_nodes: int
    num_edges: int


def _find_column(columns, candidates, kind):
    lower_to_original = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    raise ValueError(
        f"Could not identify {kind} column. "
        f"Available columns: {list(columns)}"
    )


def _grouped_split_indices(edge_index, ratios, seed):
    """
    Split edges by unordered node pair.

    Both u->v and v->u, as well as duplicate rows for that pair,
    are assigned to the same partition.
    """
    num_edges = edge_index.size(1)

    if num_edges == 0:
        return [np.empty(0, dtype=np.int64) for _ in ratios]

    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to 1.")

    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()

    groups = {}
    for idx, (u, v) in enumerate(zip(src, dst)):
        key = (min(int(u), int(v)), max(int(u), int(v)))
        groups.setdefault(key, []).append(idx)

    rng = np.random.default_rng(seed)
    keys = list(groups.keys())
    rng.shuffle(keys)

    targets = np.asarray(ratios, dtype=float) * num_edges
    counts = np.zeros(len(ratios), dtype=float)
    assigned = [[] for _ in ratios]

    # Assign each complete node-pair group to the partition
    # with the largest remaining edge-count deficit.
    for key in keys:
        indices = groups[key]
        split_id = int(np.argmax(targets - counts))
        assigned[split_id].extend(indices)
        counts[split_id] += len(indices)

    return [
        np.asarray(sorted(indices), dtype=np.int64)
        for indices in assigned
    ]


def _degree_features(edge_index, num_nodes):
    if edge_index.numel() == 0:
        in_degree = torch.zeros(num_nodes)
        out_degree = torch.zeros(num_nodes)
    else:
        src, dst = edge_index
        out_degree = torch.bincount(src, minlength=num_nodes).float()
        in_degree = torch.bincount(dst, minlength=num_nodes).float()

    return torch.stack(
        [
            in_degree,
            out_degree,
            in_degree + out_degree,
            torch.log1p(in_degree),
            torch.log1p(out_degree),
        ],
        dim=1,
    )


def load_bitcoin_alpha_csv(
    csv_path,
    seed: int = 1,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    train_context_ratio: float = 0.80,
    source_column: Optional[str] = None,
    target_column: Optional[str] = None,
    rating_column: Optional[str] = None,
) -> BitcoinAlphaSplit:
    """
    Leakage-resistant directed edge split.

    First, unordered node pairs are assigned to train/validation/test.
    Then the training partition is divided into context edges and
    training prediction targets, again by unordered node pair.

    DUNE and BUDDY must use train_edge_index as their context graph.
    """

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Dataset split ratios must sum to 1.")

    if train_ratio <= 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Invalid dataset split ratios.")

    if not 0.0 < train_context_ratio < 1.0:
        raise ValueError("train_context_ratio must be between 0 and 1.")

    frame = pd.read_csv(
    Path(csv_path),
    header=None,
    names=["source", "target", "rating", "timestamp"],
)

    src_col = source_column or _find_column(
        frame.columns,
        ["source", "src", "source_node", "node1", "from"],
        "source",
    )
    dst_col = target_column or _find_column(
        frame.columns,
        ["target", "dst", "target_node", "node2", "to"],
        "target",
    )
    rating_col = rating_column or _find_column(
        frame.columns,
        ["rating", "weight", "sign", "label"],
        "rating",
    )

    frame = frame[[src_col, dst_col, rating_col]].dropna().copy()

    if frame.empty:
        raise ValueError("CSV contains no usable edges.")

    frame[rating_col] = pd.to_numeric(
        frame[rating_col], errors="raise"
    )

    nodes = pd.Index(
        pd.unique(
            pd.concat(
                [frame[src_col], frame[dst_col]],
                ignore_index=True,
            )
        )
    )

    node_to_id = {node: idx for idx, node in enumerate(nodes.tolist())}

    src = frame[src_col].map(node_to_id).to_numpy()
    dst = frame[dst_col].map(node_to_id).to_numpy()

    edge_index_all = torch.tensor(
        np.stack([src, dst]), dtype=torch.long
    )
    ratings = torch.tensor(
        frame[rating_col].to_numpy(), dtype=torch.float32
    )

    num_edges = edge_index_all.size(1)
    num_nodes = len(nodes)

        # Stage 1: pair-aware train/validation/test split.
    train_ids, val_ids, test_ids = _grouped_split_indices(
        edge_index_all,
        [train_ratio, val_ratio, test_ratio],
        seed,
    )

    train_ids = torch.as_tensor(train_ids, dtype=torch.long)
    val_ids = torch.as_tensor(val_ids, dtype=torch.long)
    test_ids = torch.as_tensor(test_ids, dtype=torch.long)

    train_partition_edges = edge_index_all[:, train_ids]
    train_partition_y = ratings[train_ids]

    # Stage 2: separate training context from training targets.
    context_local_ids, target_local_ids = _grouped_split_indices(
        train_partition_edges,
        [train_context_ratio, 1.0 - train_context_ratio],
        seed + 1,
    )

    context_local_ids = torch.as_tensor(
        context_local_ids, dtype=torch.long
    )
    target_local_ids = torch.as_tensor(
        target_local_ids, dtype=torch.long
    )

    context_edges = train_partition_edges[:, context_local_ids]
    train_targets = train_partition_edges[:, target_local_ids]
    train_y = train_partition_y[target_local_ids]

    val_edges = edge_index_all[:, val_ids]
    test_edges = edge_index_all[:, test_ids]

    # Node features use context edges only.
    x = _degree_features(context_edges, num_nodes)

    return BitcoinAlphaSplit(
        x=x,
        train_edge_index=context_edges.contiguous(),
        train_edge_label_index=train_targets.contiguous(),
        train_y=train_y.contiguous(),
        val_edge_label_index=val_edges.contiguous(),
        val_y=ratings[val_ids].contiguous(),
        test_edge_label_index=test_edges.contiguous(),
        test_y=ratings[test_ids].contiguous(),
        node_to_id=node_to_id,
        id_to_node=nodes.tolist(),
        num_nodes=num_nodes,
        num_edges=num_edges,
    )


def build_buddy_structural_features(
    split: BitcoinAlphaSplit,
    max_hash_hops: int = 2,
    minhash_num_perm: int = 128,
    hll_p: int = 8,
    use_zero_one: bool = True,
    floor_sf: bool = True,
    batch_size: int = 100_000,
):
    """
    Build all BUDDY query features from context-only hash tables.
    """

    if max_hash_hops not in (1, 2, 3):
        raise ValueError("max_hash_hops must be 1, 2, or 3.")

    from BUDDY.hashing import ElphHashes

    from types import SimpleNamespace

    args = SimpleNamespace(
        max_hash_hops=max_hash_hops,
        floor_sf=floor_sf,
        minhash_num_perm=minhash_num_perm,
        hll_p=hll_p,
        use_zero_one=use_zero_one,
    )

    hasher = ElphHashes(args)

    # IMPORTANT: only context edges enter the hash tables.
    hash_table, cards = hasher.build_hash_tables(
        split.num_nodes,
        split.train_edge_index,
    )

    def features(edge_index):
        links = edge_index.t().contiguous()

        if links.numel() == 0:
            return torch.empty(
                (0, max_hash_hops * (max_hash_hops + 2)),
                dtype=torch.float32,
            )

        return hasher.get_subgraph_features(
            links,
            hash_table,
            cards,
            batch_size=batch_size,
        )

    return {
        "train": features(split.train_edge_label_index),
        "val": features(split.val_edge_label_index),
        "test": features(split.test_edge_label_index),
    }
