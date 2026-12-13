# SPDX-License-Identifier: MIT
# Copyright (c) 2023 BioX-NKU. Source attribution: src/NOTICE.md.
"""Deterministic seeding, validation stopping and numeric training logs."""
import random
import numpy as np
import torch


def setup_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


class EarlyStopping:

    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(
                f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ..."
            )
        model.save_model_dict(path)
        self.val_loss_min = val_loss


def record_loss_log(
    pretrain_r_loss,
    pretrain_r_kl,
    pretrain_r_loss_val,
    pretrain_r_kl_val,
    pretrain_a_loss,
    pretrain_a_kl,
    pretrain_a_loss_val,
    pretrain_a_kl_val,
    train_loss,
    train_kl,
    train_discriminator,
    train_loss_val,
    train_kl_val,
    train_discriminator_val,
    path,
):
    import json
    from pathlib import Path

    curves = dict(
        pretrain_r_loss=pretrain_r_loss,
        pretrain_r_kl=pretrain_r_kl,
        pretrain_r_loss_val=pretrain_r_loss_val,
        pretrain_r_kl_val=pretrain_r_kl_val,
        pretrain_a_loss=pretrain_a_loss,
        pretrain_a_kl=pretrain_a_kl,
        pretrain_a_loss_val=pretrain_a_loss_val,
        pretrain_a_kl_val=pretrain_a_kl_val,
        train_loss=train_loss,
        train_kl=train_kl,
        train_discriminator=train_discriminator,
        train_loss_val=train_loss_val,
        train_kl_val=train_kl_val,
        train_discriminator_val=train_discriminator_val,
    )
    curves = {k: np.asarray(v).tolist() for k, v in curves.items()}
    (Path(path) / "training_curves.json").write_text(json.dumps(curves, indent=2))
