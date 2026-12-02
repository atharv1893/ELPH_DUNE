
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.bitcoin_alpha import (
    load_bitcoin_alpha_csv,
    build_buddy_structural_features,
)
CSV_PATH = "db/soc-sign-bitcoinalpha.csv"


def pair_set(edge_index):
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    return {
        (min(u, v), max(u, v))
        for u, v in zip(src, dst)
    }


split = load_bitcoin_alpha_csv(
    CSV_PATH,
    seed=1,
    train_ratio=0.80,
    val_ratio=0.10,
    test_ratio=0.10,
    train_context_ratio=0.80,
)

context_pairs = pair_set(split.train_edge_index)
train_target_pairs = pair_set(split.train_edge_label_index)
val_pairs = pair_set(split.val_edge_label_index)
test_pairs = pair_set(split.test_edge_label_index)

print("\n========== BITCOIN ALPHA SPLIT AUDIT ==========")
print("Nodes:", split.num_nodes)
print("Original edges:", split.num_edges)

print("\nContext edges:", split.train_edge_index.size(1))
print("Training targets:", split.train_edge_label_index.size(1))
print("Validation targets:", split.val_edge_label_index.size(1))
print("Test targets:", split.test_edge_label_index.size(1))

print("\n========== PAIR OVERLAP CHECKS ==========")
print("Context / train-target overlap:",
      len(context_pairs & train_target_pairs))
print("Context / validation overlap:",
      len(context_pairs & val_pairs))
print("Context / test overlap:",
      len(context_pairs & test_pairs))
print("Train-target / validation overlap:",
      len(train_target_pairs & val_pairs))
print("Train-target / test overlap:",
      len(train_target_pairs & test_pairs))
print("Validation / test overlap:",
      len(val_pairs & test_pairs))

assert not (context_pairs & train_target_pairs)
assert not (context_pairs & val_pairs)
assert not (context_pairs & test_pairs)
assert not (train_target_pairs & val_pairs)
assert not (train_target_pairs & test_pairs)
assert not (val_pairs & test_pairs)

print("\nAll unordered-pair overlap checks passed.")

print("\n========== BUDDY FEATURE CHECK ==========")
features = build_buddy_structural_features(
    split,
    max_hash_hops=2,
)

for name, tensor in features.items():
    print(
        name,
        "shape:", tuple(tensor.shape),
        "finite:", bool(tensor.isfinite().all()),
    )
    assert tensor.isfinite().all()

print("\nBUDDY structural feature audit passed.")
