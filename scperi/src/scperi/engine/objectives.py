# SPDX-License-Identifier: MIT
# Copyright (c) 2023 BioX-NKU. Source attribution: src/NOTICE.md.
"""Reconstruction, cross-modal and adversarial forward objectives."""
import numpy as np
import torch


class RouteObjectives:

    def forward_R2R(self, RNA_input, r_loss, kl_div_w, forward_type):
        latent_layer, mu, d = self.R_translator(self.RNA_encoder(RNA_input), forward_type)
        predict_RNA = self.RNA_decoder(latent_layer)
        reconstruct_loss = r_loss(predict_RNA, RNA_input)
        kl_div_r = -0.5 * torch.mean(1 + d - mu.pow(2) - d.exp())
        loss = reconstruct_loss + kl_div_w * kl_div_r
        return (loss, reconstruct_loss, kl_div_r)

    def forward_A2A(self, ATAC_input, a_loss, kl_div_w, forward_type):
        latent_layer, mu, d = self.A_translator(self.ATAC_encoder(ATAC_input), forward_type)
        predict_ATAC = self.ATAC_decoder(latent_layer)
        reconstruct_loss = a_loss(predict_ATAC, ATAC_input)
        kl_div_a = -0.5 * torch.mean(1 + d - mu.pow(2) - d.exp())
        loss = reconstruct_loss + kl_div_w * kl_div_a
        return (loss, reconstruct_loss, kl_div_a)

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
        RNA_input, ATAC_input = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)
        R2 = self.RNA_encoder(RNA_input)
        A2 = self.ATAC_encoder(ATAC_input)
        if forward_type == "train":
            R2R, R2A, mu_r, sigma_r = self.translator.train_model(R2, "RNA")
            A2R, A2A, mu_a, sigma_a = self.translator.train_model(A2, "ATAC")
        elif forward_type == "test":
            R2R, R2A, mu_r, sigma_r = self.translator.test_model(R2, "RNA")
            A2R, A2A, mu_a, sigma_a = self.translator.test_model(A2, "ATAC")
        R2R = self.RNA_decoder(R2R)
        R2A = self.ATAC_decoder(R2A)
        A2R = self.RNA_decoder(A2R)
        A2A = self.ATAC_decoder(A2A)
        lossR2R = r_loss(R2R, RNA_input)
        lossA2R = r_loss(A2R, RNA_input)
        lossR2A = a_loss(R2A, ATAC_input)
        lossA2A = a_loss(A2A, ATAC_input)
        if kl_div_mean:
            kl_div_r = -0.5 * torch.mean(1 + sigma_r - mu_r.pow(2) - sigma_r.exp())
            kl_div_a = -0.5 * torch.mean(1 + sigma_a - mu_a.pow(2) - sigma_a.exp())
        else:
            kl_div_r = torch.clamp(
                -0.5 * torch.sum(1 + sigma_r - mu_r.pow(2) - sigma_r.exp()), 0, 10000
            )
            kl_div_a = torch.clamp(
                -0.5 * torch.sum(1 + sigma_a - mu_a.pow(2) - sigma_a.exp()), 0, 10000
            )
        r_loss_w, a_loss_w, d_loss_w, kl_div_R, kl_div_A, kl_div_w = loss_weight
        reconstruct_loss = r_loss_w * (lossR2R + lossA2R) + a_loss_w * (lossR2A + lossA2A)
        kl_div = kl_div_r + kl_div_a
        loss_g = kl_div_w * kl_div + reconstruct_loss
        return (reconstruct_loss, kl_div, loss_g)

    def forward_discriminator(
        self, batch_samples, RNA_input_dim, ATAC_input_dim, d_loss, forward_type
    ):
        RNA_input, ATAC_input = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)
        R2 = self.RNA_encoder(RNA_input)
        A2 = self.ATAC_encoder(ATAC_input)
        if forward_type == "train":
            R2R, R2A, mu_r, sigma_r = self.translator.train_model(R2, "RNA")
            A2R, A2A, mu_a, sigma_a = self.translator.train_model(A2, "ATAC")
        elif forward_type == "test":
            R2R, R2A, mu_r, sigma_r = self.translator.test_model(R2, "RNA")
            A2R, A2A, mu_a, sigma_a = self.translator.test_model(A2, "ATAC")
        batch_size = batch_samples.shape[0]
        temp1 = np.random.rand(batch_size)
        temp = [0 for item in temp1]
        for i in range(len(temp1)):
            if temp1[i] > 0.8:
                temp[i] = temp1[i]
            elif temp1[i] <= 0.8 and temp1[i] > 0.5:
                temp[i] = 0.8
            elif temp1[i] <= 0.5 and temp1[i] > 0.2:
                temp[i] = 0.2
            else:
                temp[i] = temp1[i]
        input_data_a = torch.stack(
            [A2[i] if temp[i] > 0.5 else R2A[i] for i in range(batch_size)], dim=0
        )
        input_data_r = torch.stack(
            [R2[i] if temp[i] > 0.5 else A2R[i] for i in range(batch_size)], dim=0
        )
        predict_atac = self.discriminator_A(input_data_a)
        predict_rna = self.discriminator_R(input_data_r)
        loss1 = d_loss(predict_atac.reshape(batch_size), torch.tensor(temp).cuda().float())
        loss2 = d_loss(predict_rna.reshape(batch_size), torch.tensor(temp).cuda().float())
        return loss1 + loss2
