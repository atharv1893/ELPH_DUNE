"""DUNE node encoder adapter for end-to-end ELPH/BUDDY link prediction.

This deliberately exposes node embeddings rather than node-classification
logits. The complex/unitary convolutions are shared by all candidate links in
one graph forward pass, and gradients remain connected to the link loss.
"""

import torch
from torch import nn

try:
    from .complex_valued_layers import UnitaryGCNConvLayer
except ImportError:  # support running with DUNE/ on PYTHONPATH
    from complex_valued_layers import UnitaryGCNConvLayer


class DUNENodeEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int = 2,
                 dropout: float = 0.0, taylor_terms: int = 8):
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be >= 1')
        self.input_projection = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList([
            UnitaryGCNConvLayer(
                hidden_channels, hidden_channels, dropout=dropout,
                residual=(layer > 0), T=taylor_terms,
            )
            for layer in range(num_layers)
        ])
        self.output_projection = nn.Linear(2 * hidden_channels, hidden_channels)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f'x must be [num_nodes, num_features], got {tuple(x.shape)}')
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError('edge_index must have shape [2, num_edges]')
        h = self.input_projection(x)
        for conv in self.convs:
            h = conv(h, edge_index)
        # Retain both channels of the complex representation for the link task.
        h = torch.cat((h.real, h.imag), dim=-1)
        h = self.output_projection(h)
        return torch.nn.functional.dropout(h, p=self.dropout, training=self.training)
