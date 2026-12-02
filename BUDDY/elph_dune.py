"""Integrated DUNE + BUDDY link-prediction model."""

import torch
from torch import nn

# try:
#     from .buddy import BUDDY
#     from ..DUNE.dune_encoder import DUNENodeEncoder
# except ImportError:
from .buddy import BUDDY
from DUNE.dune_encoder import DUNENodeEncoder



class DUNEBUDDY(nn.Module):

    def __init__(
        self,
        args,
        num_node_features: int,
        num_dune_layers: int = 2,
        dune_dropout: float = 0.0,
        taylor_terms: int = 8,
        buddy_num_features: int = None,
        node_embedding=None
    ):
        super().__init__()

        if not bool(getattr(args, 'use_dune_embedding', False)):
            raise ValueError(
                'Set args.use_dune_embedding=True before constructing DUNEBUDDY'
            )

        self.dune_encoder = DUNENodeEncoder(
            in_channels=num_node_features,
            hidden_channels=args.hidden_channels,
            num_layers=num_dune_layers,
            dropout=dune_dropout,
            taylor_terms=taylor_terms,
        )

        if buddy_num_features is None:
            buddy_num_features = num_node_features

        self.buddy = BUDDY(
            args,
            num_features=buddy_num_features,
            node_embedding=node_embedding
        )

    def encode_nodes(self, x, edge_index):
        return self.dune_encoder(x, edge_index)

    def forward(
        self, x, edge_index, edge_label_index, sf,
        node_features=None, src_degree=None, dst_degree=None,
        RA=None, emb=None
    ):
        if edge_label_index.dim() != 2 or edge_label_index.size(0) != 2:
            raise ValueError(
                'edge_label_index must have shape [2, num_candidate_links]'
            )

        # DUNE node representations
        node_embeddings = self.encode_nodes(x, edge_index)

        # Extract source/destination DUNE representations
        if edge_label_index.numel() and (
            edge_label_index.min() < 0 or edge_label_index.max() >= x.size(0)
        ):
            raise ValueError("edge_label_index contains node IDs outside x")
        pair_embeddings = node_embeddings[edge_label_index.t()]

        # Automatically obtain raw BUDDY node features
        if node_features is None and self.buddy.use_feature:
            node_features = x[edge_label_index.t()]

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



# Backward-compatible alias for existing scripts; the architecture is DUNE + BUDDY.
ELPHDUNE = DUNEBUDDY
