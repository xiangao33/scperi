"""Compose the global engine, predictive feature bypass and bounded interaction."""

import torch
from .engine import TrainingEngine
from .networks.features import FeatureState, PredictiveFeatureHead, local_features
from .networks.interaction import BoundedInteraction, DecoderInteraction

COMPONENTS = (
    "RNA_encoder",
    "ATAC_encoder",
    "RNA_decoder",
    "ATAC_decoder",
    "translator",
    "R_translator",
    "A_translator",
    "discriminator_R",
    "discriminator_A",
)


class PredictiveModel(DecoderInteraction, TrainingEngine):

    def route_head_prediction(self, x, h, base):
        state = self.translator.method_extra
        return state.head(x, h, base, state)

    def decode_rna(self, x, h):
        with self.edited_decoder(x):
            return self.ATAC_decoder(h)

    def forward_translator(
        self,
        batch_samples,
        RNA_input_dim,
        ATAC_input_dim,
        a_loss,
        r_loss,
        loss_weight,
        forward_type,
        kl_div_mean=False,
    ):
        x = batch_samples[:, :RNA_input_dim]
        calls = [0]

        def correct(module, args, out):
            calls[0] += 1
            return self.route_head_prediction(x, args[0], out) if calls[0] == 1 else out

        with self.edited_decoder(x):
            handle = self.ATAC_decoder.register_forward_hook(correct)
            try:
                result = super().forward_translator(
                    batch_samples,
                    RNA_input_dim,
                    ATAC_input_dim,
                    a_loss,
                    r_loss,
                    loss_weight,
                    forward_type,
                    kl_div_mean,
                )
            finally:
                handle.remove()
        if forward_type == "train" and self.RNA_encoder.training:
            self.translator.method_extra.updates.add_(1)
        return result


def attach_features(model, stats, recipe):
    device = next(model.translator.parameters()).device
    devices = [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(19193)
        state = FeatureState(stats).to(device)
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(19193)
        state.add_module(
            "head",
            PredictiveFeatureHead(recipe, model.RNA_data.shape[1], len(stats["center"])).to(device),
        )
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(19193)
        state.add_module("bounded_fusion", BoundedInteraction().to(device))
    model.translator.add_module("method_extra", state)
