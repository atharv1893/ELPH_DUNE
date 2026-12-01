"""End-to-end DUNE + ELPH/BUDDY link-prediction model."""

import torch
from torch import nn

try:
    from .buddy import BUDDY
    from ..DUNE.dune_encoder import DUNENodeEncoder
except ImportError:
    from buddy import BUDDY
    from DUNE.dune_encoder import DUNENodeEncoder


class ELPHDUNE(nn.Module):
    """Encode the graph with DUNE, then score candidate links with BUDDY.

    Args passed to BUDDY must include ``use_dune_embedding=True``. ``sf`` is
    the precomputed ELPH/BUDDY structural-feature tensor for each candidate
    edge. ``edge_label_index`` contains source/destination node IDs.
    """

    def __init__(self, args, num_node_features: int, num_dune_layers: int = 2,
                 dune_dropout: float = 0.0, taylor_terms: int = 8,
                 buddy_num_features: int = None, node_embedding=None):
        super().__init__()
        if not bool(getattr(args, 'use_dune_embedding', False)):
            raise ValueError('Set args.use_dune_embedding=True before constructing ELPHDUNE')
        self.dune_encoder = DUNENodeEncoder(
            in_channels=num_node_features,
            hidden_channels=args.hidden_channels,
            num_layers=num_dune_layers,
            dropout=dune_dropout,
            taylor_terms=taylor_terms,
        )
        self.buddy = BUDDY(args, num_features=buddy_num_features,
                           node_embedding=node_embedding)

    def encode_nodes(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.dune_encoder(x, edge_index)

    def forward(self, x, edge_index, edge_label_index, sf, node_features=None,
                src_degree=None, dst_degree=None, RA=None, emb=None):
        if edge_label_index.dim() != 2 or edge_label_index.size(0) != 2:
            raise ValueError('edge_label_index must have shape [2, num_candidate_links]')
        node_embeddings = self.encode_nodes(x, edge_index)
        # [2, E, H] -> [E, 2, H], matching BUDDY's pairwise feature interface.
        pair_embeddings = node_embeddings[edge_label_index.t()]
        scores = self.buddy(
            sf=sf,
            node_features=node_features,
            src_degree=src_degree,
            dst_degree=dst_degree,
            RA=RA,
            emb=emb,
            dune_emb=pair_embeddings,
        )
        return scores
