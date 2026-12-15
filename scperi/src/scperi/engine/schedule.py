# SPDX-License-Identifier: MIT
# Copyright (c) 2023 BioX-NKU. Source attribution: src/NOTICE.md.
"""Pretraining, joint optimization and native validation/checkpoint schedule.

Validation monitors reconstruction MSE (weighted across all four routes
during joint training), excluding KL and adversarial terms. Pretraining
validation uses latent means; joint validation samples latents. Early
stopping restores the best checkpoint; reaching an epoch budget keeps
the final epoch. Prediction uses latent means.
"""
import os
import time
import logging
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from .datasets import RNA_ATAC_dataset, Single_omics_dataset
from .callbacks import setup_seed, EarlyStopping, record_loss_log
from .logging import create_logger


class TrainingSchedule:

    def train(
        self,
        loss_weight: list,
        train_id_r: list,
        train_id_a: list,
        validation_id_r: list,
        validation_id_a: list,
        R_encoder_lr: float = 0.001,
        A_encoder_lr: float = 0.001,
        R_decoder_lr: float = 0.001,
        A_decoder_lr: float = 0.001,
        R_translator_lr: float = 0.001,
        A_translator_lr: float = 0.001,
        translator_lr: float = 0.001,
        discriminator_lr: float = 0.005,
        R2R_pretrain_epoch: int = 100,
        A2A_pretrain_epoch: int = 100,
        lock_encoder_and_decoder: bool = False,
        translator_epoch: int = 200,
        patience: int = 50,
        batch_size: int = 64,
        r_loss=nn.MSELoss(size_average=True),
        a_loss=nn.MSELoss(size_average=True),
        d_loss=nn.BCELoss(size_average=True),
        output_path: str = None,
        seed: int = 19193,
        kl_mean: bool = True,
        R_pretrain_kl_warmup: int = 50,
        A_pretrain_kl_warmup: int = 50,
        translation_kl_warmup: int = 50,
        load_model: str = None,
        logging_path: str = None,
    ):
        if not logging_path is None:
            file_handle = open(logging_path + "/Parameters_Record.txt", mode="a")
            file_handle.writelines(
                [
                    "------------------------------\nTrain Parameters\nR_encoder_lr: "
                    + str(R_encoder_lr)
                    + "\n",
                    "A_encoder_lr: " + str(A_encoder_lr) + "\n",
                    "R_decoder_lr: " + str(R_decoder_lr) + "\n",
                    "A_decoder_lr: " + str(A_decoder_lr) + "\n",
                    "R_translator_lr: " + str(R_translator_lr) + "\n",
                    "A_translator_lr: " + str(A_translator_lr) + "\n",
                    "translator_lr: " + str(translator_lr) + "\n",
                    "discriminator_lr: " + str(discriminator_lr) + "\n",
                    "R2R_pretrain_epoch: " + str(R2R_pretrain_epoch) + "\n",
                    "A2A_pretrain_epoch: " + str(A2A_pretrain_epoch) + "\n",
                    "lock_encoder_and_decoder: " + str(lock_encoder_and_decoder) + "\n",
                    "translator_epoch: " + str(translator_epoch) + "\n",
                    "patience: " + str(patience) + "\n",
                    "batch_size: " + str(batch_size) + "\n",
                    "r_loss: " + str(r_loss) + "\n",
                    "a_loss: " + str(a_loss) + "\n",
                    "d_loss: " + str(d_loss) + "\n",
                    "loss_weight: " + str(loss_weight) + "\n",
                    "seed: " + str(seed) + "\n",
                    "kl_mean: " + str(kl_mean) + "\n",
                    "R_pretrain_kl_warmup: " + str(R_pretrain_kl_warmup) + "\n",
                    "A_pretrain_kl_warmup: " + str(A_pretrain_kl_warmup) + "\n",
                    "translation_kl_warmup: " + str(translation_kl_warmup) + "\n",
                    "load_model: " + str(load_model) + "\n",
                ]
            )
            file_handle.close()
        my_logger = create_logger(
            name="Trainer", ch=True, fh=False, levelname=logging.INFO, overwrite=False
        )
        self.is_train_finished = False
        if output_path is None:
            output_path = "."
        if not load_model is None:
            my_logger.info("load pretrained model from path: " + str(load_model) + "/model/")
            self.RNA_encoder.load_state_dict(torch.load(load_model + "/model/RNA_encoder.pt"))
            self.ATAC_encoder.load_state_dict(torch.load(load_model + "/model/ATAC_encoder.pt"))
            self.RNA_decoder.load_state_dict(torch.load(load_model + "/model/RNA_decoder.pt"))
            self.ATAC_decoder.load_state_dict(torch.load(load_model + "/model/ATAC_decoder.pt"))
            self.translator.load_state_dict(torch.load(load_model + "/model/translator.pt"))
            self.discriminator_A.load_state_dict(
                torch.load(load_model + "/model/discriminator_A.pt")
            )
            self.discriminator_R.load_state_dict(
                torch.load(load_model + "/model/discriminator_R.pt")
            )
        if not seed is None:
            setup_seed(seed)
        RNA_input_dim = self.RNA_data.shape[1]
        ATAC_input_dim = self.ATAC_data.shape[1]
        cell_count = len(train_id_r)
        self.train_dataset = RNA_ATAC_dataset(self.RNA_data, self.ATAC_data, train_id_r, train_id_a)
        self.validation_dataset = RNA_ATAC_dataset(
            self.RNA_data, self.ATAC_data, validation_id_r, validation_id_a
        )
        if cell_count % batch_size == 1:
            self.train_dataloader = DataLoader(
                self.train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                drop_last=True,
            )
        else:
            self.train_dataloader = DataLoader(
                self.train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=self.num_workers,
            )
        self.validation_dataloader = DataLoader(
            self.validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        self.optimizer_R_encoder = torch.optim.Adam(self.RNA_encoder.parameters(), lr=R_encoder_lr)
        self.optimizer_A_encoder = torch.optim.Adam(
            self.ATAC_encoder.parameters(), lr=A_encoder_lr, weight_decay=0
        )
        self.optimizer_R_decoder = torch.optim.Adam(self.RNA_decoder.parameters(), lr=R_decoder_lr)
        self.optimizer_A_decoder = torch.optim.Adam(
            self.ATAC_decoder.parameters(), lr=A_decoder_lr, weight_decay=0
        )
        self.optimizer_R_translator = torch.optim.Adam(
            self.R_translator.parameters(), lr=R_translator_lr
        )
        self.optimizer_A_translator = torch.optim.Adam(
            self.A_translator.parameters(), lr=A_translator_lr
        )
        self.optimizer_translator = torch.optim.Adam(self.translator.parameters(), lr=translator_lr)
        self.optimizer_discriminator_A = torch.optim.SGD(
            self.discriminator_A.parameters(), lr=discriminator_lr
        )
        self.optimizer_discriminator_R = torch.optim.SGD(
            self.discriminator_R.parameters(), lr=discriminator_lr
        )
        self.early_stopping_R2R = EarlyStopping(patience=patience, verbose=False)
        self.early_stopping_A2A = EarlyStopping(patience=patience, verbose=False)
        self.early_stopping_all = EarlyStopping(patience=patience, verbose=False)
        if not os.path.exists(output_path + "/model"):
            os.mkdir(output_path + "/model")
        my_logger.info("RNA pretraining ...")
        pretrain_r_loss, pretrain_r_kl, pretrain_r_loss_val, pretrain_r_kl_val = ([], [], [], [])
        with tqdm(total=R2R_pretrain_epoch, ncols=100) as pbar:
            pbar.set_description("RNA pretrain")
            for epoch in range(R2R_pretrain_epoch):
                pretrain_r_loss_, pretrain_r_kl_, pretrain_r_loss_val_, pretrain_r_kl_val_ = (
                    [],
                    [],
                    [],
                    [],
                )
                self.set_train()
                for idx, batch_samples in enumerate(self.train_dataloader):
                    if torch.cuda.is_available():
                        batch_samples = batch_samples.cuda().to(torch.float32)
                    RNA_input, ATAC_input = torch.split(
                        batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1
                    )
                    weight_temp = loss_weight.copy()
                    if epoch < R_pretrain_kl_warmup:
                        weight_temp[3] = loss_weight[3] * epoch / R_pretrain_kl_warmup
                    loss, reconstruct_loss, kl_div_r = self.forward_R2R(
                        RNA_input, r_loss, weight_temp[3], "train"
                    )
                    self.optimizer_R_encoder.zero_grad()
                    self.optimizer_R_decoder.zero_grad()
                    self.optimizer_R_translator.zero_grad()
                    loss.backward()
                    self.optimizer_R_encoder.step()
                    self.optimizer_R_decoder.step()
                    self.optimizer_R_translator.step()
                    pretrain_r_loss_.append(reconstruct_loss.item())
                    pretrain_r_kl_.append(kl_div_r.item())
                self.set_eval()
                for idx, batch_samples in enumerate(self.validation_dataloader):
                    if torch.cuda.is_available():
                        batch_samples = batch_samples.cuda().to(torch.float32)
                    RNA_input, ATAC_input = torch.split(
                        batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1
                    )
                    loss, reconstruct_loss, kl_div_r = self.forward_R2R(
                        RNA_input, r_loss, weight_temp[3], "test"
                    )
                    pretrain_r_loss_val_.append(reconstruct_loss.item())
                    pretrain_r_kl_val_.append(kl_div_r.item())
                pretrain_r_loss.append(np.mean(pretrain_r_loss_))
                pretrain_r_kl.append(np.mean(pretrain_r_kl_))
                pretrain_r_loss_val.append(np.mean(pretrain_r_loss_val_))
                pretrain_r_kl_val.append(np.mean(pretrain_r_kl_val_))
                self.early_stopping_R2R(np.mean(pretrain_r_loss_val_), self, output_path)
                time.sleep(0.01)
                pbar.update(1)
                pbar.set_postfix(
                    train="{:.4f}".format(np.mean(pretrain_r_loss_)),
                    val="{:.4f}".format(np.mean(pretrain_r_loss_val_)),
                )
                if self.early_stopping_R2R.early_stop:
                    my_logger.info(
                        "RNA pretraining early stop, validation loss does not improve in "
                        + str(patience)
                        + " epoches!"
                    )
                    self.RNA_encoder.load_state_dict(
                        torch.load(output_path + "/model/RNA_encoder.pt")
                    )
                    self.RNA_decoder.load_state_dict(
                        torch.load(output_path + "/model/RNA_decoder.pt")
                    )
                    self.R_translator.load_state_dict(
                        torch.load(output_path + "/model/R_translator.pt")
                    )
                    break
        pretrain_a_loss, pretrain_a_kl, pretrain_a_loss_val, pretrain_a_kl_val = ([], [], [], [])
        my_logger.info("ADT pretraining ...")
        with tqdm(total=A2A_pretrain_epoch, ncols=100) as pbar:
            pbar.set_description("ADT pretrain")
            for epoch in range(A2A_pretrain_epoch):
                pretrain_a_loss_, pretrain_a_kl_, pretrain_a_loss_val_, pretrain_a_kl_val_ = (
                    [],
                    [],
                    [],
                    [],
                )
                self.set_train()
                for idx, batch_samples in enumerate(self.train_dataloader):
                    if torch.cuda.is_available():
                        batch_samples = batch_samples.cuda().to(torch.float32)
                    RNA_input, ATAC_input = torch.split(
                        batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1
                    )
                    weight_temp = loss_weight.copy()
                    if epoch < A_pretrain_kl_warmup:
                        weight_temp[4] = loss_weight[4] * epoch / A_pretrain_kl_warmup
                    loss, reconstruct_loss, kl_div_a = self.forward_A2A(
                        ATAC_input, a_loss, weight_temp[4], "train"
                    )
                    self.optimizer_A_encoder.zero_grad()
                    self.optimizer_A_decoder.zero_grad()
                    self.optimizer_A_translator.zero_grad()
                    loss.backward()
                    self.optimizer_A_encoder.step()
                    self.optimizer_A_decoder.step()
                    self.optimizer_A_translator.step()
                    pretrain_a_loss_.append(reconstruct_loss.item())
                    pretrain_a_kl_.append(kl_div_a.item())
                self.set_eval()
                for idx, batch_samples in enumerate(self.validation_dataloader):
                    if torch.cuda.is_available():
                        batch_samples = batch_samples.cuda().to(torch.float32)
                    RNA_input, ATAC_input = torch.split(
                        batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1
                    )
                    loss, reconstruct_loss, kl_div_a = self.forward_A2A(
                        ATAC_input, a_loss, weight_temp[4], "test"
                    )
                    pretrain_a_loss_val_.append(reconstruct_loss.item())
                    pretrain_a_kl_val_.append(kl_div_a.item())
                pretrain_a_loss.append(np.mean(pretrain_a_loss_))
                pretrain_a_kl.append(np.mean(pretrain_a_kl_))
                pretrain_a_loss_val.append(np.mean(pretrain_a_loss_val_))
                pretrain_a_kl_val.append(np.mean(pretrain_a_kl_val_))
                self.early_stopping_A2A(np.mean(pretrain_a_loss_val_), self, output_path)
                time.sleep(0.01)
                pbar.update(1)
                pbar.set_postfix(
                    train="{:.4f}".format(np.mean(pretrain_a_loss_)),
                    val="{:.4f}".format(np.mean(pretrain_a_loss_val_)),
                )
                if self.early_stopping_A2A.early_stop:
                    my_logger.info(
                        "ADT pretraining early stop, validation loss does not improve in "
                        + str(patience)
                        + " epoches!"
                    )
                    self.ATAC_encoder.load_state_dict(
                        torch.load(output_path + "/model/ATAC_encoder.pt")
                    )
                    self.ATAC_decoder.load_state_dict(
                        torch.load(output_path + "/model/ATAC_decoder.pt")
                    )
                    self.A_translator.load_state_dict(
                        torch.load(output_path + "/model/A_translator.pt")
                    )
                    break
        (
            train_loss,
            train_kl,
            train_discriminator,
            train_loss_val,
            train_kl_val,
            train_discriminator_val,
        ) = ([], [], [], [], [], [])
        my_logger.info("Integrative training ...")
        with tqdm(total=translator_epoch, ncols=100) as pbar:
            pbar.set_description("Integrative training")
            for epoch in range(translator_epoch):
                (
                    train_loss_,
                    train_kl_,
                    train_discriminator_,
                    train_loss_val_,
                    train_kl_val_,
                    train_discriminator_val_,
                ) = ([], [], [], [], [], [])
                self.set_train()
                for idx, batch_samples in enumerate(self.train_dataloader):
                    if torch.cuda.is_available():
                        batch_samples = batch_samples.cuda().to(torch.float32)
                    RNA_input, ATAC_input = torch.split(
                        batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1
                    )
                    loss_d = self.forward_discriminator(
                        batch_samples, RNA_input_dim, ATAC_input_dim, d_loss, "train"
                    )
                    self.optimizer_discriminator_R.zero_grad()
                    self.optimizer_discriminator_A.zero_grad()
                    loss_d.backward()
                    self.optimizer_discriminator_R.step()
                    self.optimizer_discriminator_A.step()
                    weight_temp = loss_weight.copy()
                    if epoch < translation_kl_warmup:
                        weight_temp[5] = loss_weight[5] * epoch / translation_kl_warmup
                    loss_d = self.forward_discriminator(
                        batch_samples, RNA_input_dim, ATAC_input_dim, d_loss, "train"
                    )
                    reconstruct_loss, kl_div, loss_g = self.forward_translator(
                        batch_samples,
                        RNA_input_dim,
                        ATAC_input_dim,
                        a_loss,
                        r_loss,
                        weight_temp,
                        "train",
                        kl_mean,
                    )
                    if loss_d.item() < 1.35:
                        loss_g -= loss_weight[2] * loss_d
                    self.optimizer_translator.zero_grad()
                    if not lock_encoder_and_decoder:
                        self.optimizer_R_encoder.zero_grad()
                        self.optimizer_A_encoder.zero_grad()
                        self.optimizer_R_decoder.zero_grad()
                        self.optimizer_A_decoder.zero_grad()
                    loss_g.backward()
                    self.optimizer_translator.step()
                    if not lock_encoder_and_decoder:
                        self.optimizer_R_encoder.step()
                        self.optimizer_A_encoder.step()
                        self.optimizer_R_decoder.step()
                        self.optimizer_A_decoder.step()
                    train_loss_.append(reconstruct_loss.item())
                    train_kl_.append(kl_div.item())
                    train_discriminator_.append(loss_d.item())
                self.set_eval()
                for idx, batch_samples in enumerate(self.validation_dataloader):
                    if torch.cuda.is_available():
                        batch_samples = batch_samples.cuda().to(torch.float32)
                    RNA_input, ATAC_input = torch.split(
                        batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1
                    )
                    loss_d = self.forward_discriminator(
                        batch_samples, RNA_input_dim, ATAC_input_dim, d_loss, "test"
                    )
                    loss_d = self.forward_discriminator(
                        batch_samples, RNA_input_dim, ATAC_input_dim, d_loss, "test"
                    )
                    reconstruct_loss, kl_div, loss_g = self.forward_translator(
                        batch_samples,
                        RNA_input_dim,
                        ATAC_input_dim,
                        a_loss,
                        r_loss,
                        weight_temp,
                        "train",
                        kl_mean,
                    )
                    loss_g -= loss_weight[2] * loss_d
                    train_loss_val_.append(reconstruct_loss.item())
                    train_kl_val_.append(kl_div.item())
                    train_discriminator_val_.append(loss_d.item())
                train_loss.append(np.mean(train_loss_))
                train_kl.append(np.mean(train_kl_))
                train_discriminator.append(np.mean(train_discriminator_))
                train_loss_val.append(np.mean(train_loss_val_))
                train_kl_val.append(np.mean(train_kl_val_))
                train_discriminator_val.append(np.mean(train_discriminator_val_))
                self.early_stopping_all(np.mean(train_loss_val_), self, output_path)
                time.sleep(0.01)
                pbar.update(1)
                pbar.set_postfix(
                    train="{:.4f}".format(np.mean(train_loss_)),
                    val="{:.4f}".format(np.mean(train_loss_val_)),
                )
                if self.early_stopping_all.early_stop:
                    my_logger.info(
                        "Integrative training early stop, validation loss does not improve in "
                        + str(patience)
                        + " epoches!"
                    )
                    self.RNA_encoder.load_state_dict(
                        torch.load(output_path + "/model/RNA_encoder.pt")
                    )
                    self.ATAC_encoder.load_state_dict(
                        torch.load(output_path + "/model/ATAC_encoder.pt")
                    )
                    self.RNA_decoder.load_state_dict(
                        torch.load(output_path + "/model/RNA_decoder.pt")
                    )
                    self.ATAC_decoder.load_state_dict(
                        torch.load(output_path + "/model/ATAC_decoder.pt")
                    )
                    self.translator.load_state_dict(
                        torch.load(output_path + "/model/translator.pt")
                    )
                    self.discriminator_A.load_state_dict(
                        torch.load(output_path + "/model/discriminator_A.pt")
                    )
                    self.discriminator_R.load_state_dict(
                        torch.load(output_path + "/model/discriminator_R.pt")
                    )
                    break
        self.save_model_dict(output_path)
        self.is_train_finished = True
        record_loss_log(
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
            output_path,
        )
