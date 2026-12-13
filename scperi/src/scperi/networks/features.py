"""Protein-specific predictive feature encoding and residual readout."""

import torch
from torch import nn
from torch.nn import functional as F


class FeatureState(nn.Module):

    def __init__(self, stats):
        super().__init__()
        for k in ("center", "scale", "weights", "mask", "knots"):
            self.register_buffer(k, torch.as_tensor(stats[k]))
        p = len(stats["center"])
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("memory_ready", torch.zeros((), dtype=torch.bool))
        self.register_buffer("memory_sum", torch.zeros(p, 3, 128))
        self.register_buffer("memory_mass", torch.zeros(p, 3))


class PredictiveFeatureHead(nn.Module):

    def __init__(self, recipe, genes, proteins):
        super().__init__()
        for k in ("gene_mean", "gene_scale", "selected_genes"):
            self.register_buffer(k, torch.as_tensor(recipe[k]))
        self.gene_embedding = nn.Parameter(torch.randn(genes, 16) * 0.02)
        self.protein_query = nn.Parameter(torch.randn(proteins, 16) * 0.02)
        self.expression = nn.Linear(1, 16)
        self.context = nn.Linear(128, 16)
        self.key = nn.Linear(16, 16, bias=False)
        self.refine = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16))
        self.readout = nn.Parameter(torch.zeros(proteins, 16))
        self.bias = nn.Parameter(torch.zeros(proteins))
        self.register_buffer("bypass_gain", torch.tensor(1.0))

    def forward(self, x, h, base, state):
        normalized = 5 * torch.tanh((x - self.gene_mean) / self.gene_scale / 5)
        value = F.gelu(
            self.gene_embedding[self.selected_genes][None, :, :, :]
            + self.expression(normalized[:, self.selected_genes, None])
        )
        q = self.protein_query[None, :, :] + self.context(h)[:, None, :]
        evidence = value.mean(2)
        residual = torch.tanh(((evidence + q) * self.readout[None, :, :]).sum(-1) + self.bias)
        result = base.clone()
        result[:, state.mask] = base[:, state.mask] + state.scale * residual
        return result


def local_features(head, x):
    normalized = 5 * torch.tanh((x - head.gene_mean) / head.gene_scale / 5)
    value = F.gelu(
        head.gene_embedding[head.selected_genes][None, :, :, :]
        + head.expression(normalized[:, head.selected_genes, None])
    )
    return value.mean(2)
