"""Bounded interaction and temporary RNA-to-ADT decoder hooks."""

import contextlib
import torch
from torch import nn
from torch.nn import functional as F
from .features import local_features


class BoundedInteraction(nn.Module):

    def __init__(self):
        super().__init__()
        self.context = nn.Linear(128, 32, bias=False)
        self.evidence = nn.Linear(16, 32, bias=False)
        self.up = nn.Linear(32, 128, bias=False)
        nn.init.zeros_(self.up.weight)

    def score(self, hidden, evidence, weight):
        context = self.context(hidden)[:, None, :]
        interaction = F.gelu(context + self.evidence(evidence)) - F.gelu(context)
        return (interaction * (weight @ self.up.weight)[None, :, :]).sum(-1)


class DecoderInteraction:

    @contextlib.contextmanager
    def edited_decoder(self, x):
        state = self.translator.method_extra
        decoder = self.ATAC_decoder
        scope = dict(calls=0, evidence=None, delta=None)

        def begin(module, args):
            scope["calls"] += 1
            scope["delta"] = None
            scope["evidence"] = local_features(state.head, x) if scope["calls"] == 1 else None

        def capture(module, args, out):
            if scope["evidence"] is None:
                return
            score = state.bounded_fusion.score(
                args[0], scope["evidence"], module.weight[state.mask]
            )
            scope["delta"] = 0.05 * state.scale * torch.tanh(score)

        def adjust(module, args, out):
            if scope["delta"] is None:
                return out
            result = out.clone()
            result[:, state.mask] = out[:, state.mask] + scope["delta"]
            return result

        handles = [
            decoder.register_forward_pre_hook(begin),
            decoder.linear_list[-1].register_forward_hook(capture),
            decoder.bn_list[-1].register_forward_hook(adjust),
        ]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            scope.clear()
