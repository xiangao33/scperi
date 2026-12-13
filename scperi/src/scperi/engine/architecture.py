# SPDX-License-Identifier: MIT
# Copyright (c) 2023 BioX-NKU. Source attribution: src/NOTICE.md.
"""Initialize global encoders, decoders and latent translators in fixed order."""
import torch
from torch import nn
from ..networks.blocks import NetBlock
from ..networks.latent import Translator, Single_Translator


class NetworkInitialization:

    def __init__(
        self,
        RNA_data,
        ATAC_data,
        chrom_list: list,
        logging_path: str,
        R_encoder_dim_list: list,
        A_encoder_dim_list: list,
        R_decoder_dim_list: list,
        A_decoder_dim_list: list,
        R_encoder_nlayer: int = 2,
        A_encoder_nlayer: int = 2,
        R_decoder_nlayer: int = 2,
        A_decoder_nlayer: int = 2,
        R_encoder_act_list: list = [nn.LeakyReLU(), nn.LeakyReLU()],
        A_encoder_act_list: list = [nn.LeakyReLU(), nn.LeakyReLU()],
        R_decoder_act_list: list = [nn.LeakyReLU(), nn.LeakyReLU()],
        A_decoder_act_list: list = [nn.LeakyReLU(), nn.Sigmoid()],
        translator_embed_dim: int = 128,
        translator_input_dim_r: int = 128,
        translator_input_dim_a: int = 128,
        translator_embed_act_list: list = [nn.LeakyReLU(), nn.LeakyReLU(), nn.LeakyReLU()],
        discriminator_nlayer: int = 1,
        discriminator_dim_list_R: list = [128],
        discriminator_dim_list_A: list = [128],
        discriminator_act_list: list = [nn.Sigmoid()],
        dropout_rate: float = 0.1,
        R_noise_rate: float = 0.5,
        A_noise_rate: float = 0,
    ):
        if not logging_path is None:
            file_handle = open(logging_path + "/Parameters_Record.txt", mode="a")
            file_handle.writelines(
                [
                    "------------------------------\nModel Parameters\nR_encoder_nlayer: "
                    + str(R_encoder_nlayer)
                    + "\n",
                    "A_encoder_nlayer: " + str(A_encoder_nlayer) + "\n",
                    "R_decoder_nlayer: " + str(R_decoder_nlayer) + "\n",
                    "A_decoder_nlayer: " + str(A_decoder_nlayer) + "\n",
                    "R_encoder_dim_list: " + str(R_encoder_dim_list) + "\n",
                    "A_encoder_dim_list: " + str(A_encoder_dim_list) + "\n",
                    "R_decoder_dim_list: " + str(R_decoder_dim_list) + "\n",
                    "A_decoder_dim_list: " + str(A_decoder_dim_list) + "\n",
                    "R_encoder_act_list: " + str(R_encoder_act_list) + "\n",
                    "A_encoder_act_list: " + str(A_encoder_act_list) + "\n",
                    "R_decoder_act_list: " + str(R_decoder_act_list) + "\n",
                    "A_decoder_act_list: " + str(A_decoder_act_list) + "\n",
                    "translator_embed_dim: " + str(translator_embed_dim) + "\n",
                    "translator_input_dim_r: " + str(translator_input_dim_r) + "\n",
                    "translator_input_dim_a: " + str(translator_input_dim_a) + "\n",
                    "translator_embed_act_list: " + str(translator_embed_act_list) + "\n",
                    "discriminator_nlayer: " + str(discriminator_nlayer) + "\n",
                    "discriminator_dim_list_R: " + str(discriminator_dim_list_R) + "\n",
                    "discriminator_dim_list_A: " + str(discriminator_dim_list_A) + "\n",
                    "discriminator_act_list: " + str(discriminator_act_list) + "\n",
                    "dropout_rate: " + str(dropout_rate) + "\n",
                    "R_noise_rate: " + str(R_noise_rate) + "\n",
                    "A_noise_rate: " + str(A_noise_rate) + "\n",
                    "chrom_list: " + str(chrom_list) + "\n",
                ]
            )
            file_handle.close()
        self.RNA_encoder = NetBlock(
            nlayer=R_encoder_nlayer,
            dim_list=R_encoder_dim_list,
            act_list=R_encoder_act_list,
            dropout_rate=dropout_rate,
            noise_rate=R_noise_rate,
        )
        self.ATAC_encoder = NetBlock(
            nlayer=A_encoder_nlayer,
            dim_list=A_encoder_dim_list,
            act_list=A_encoder_act_list,
            dropout_rate=dropout_rate,
            noise_rate=A_noise_rate,
        )
        self.RNA_decoder = NetBlock(
            nlayer=R_decoder_nlayer,
            dim_list=R_decoder_dim_list,
            act_list=R_decoder_act_list,
            dropout_rate=dropout_rate,
            noise_rate=0,
        )
        self.ATAC_decoder = NetBlock(
            nlayer=A_decoder_nlayer,
            dim_list=A_decoder_dim_list,
            act_list=A_decoder_act_list,
            dropout_rate=dropout_rate,
            noise_rate=0,
        )
        self.R_translator = Single_Translator(
            translator_input_dim=translator_input_dim_r,
            translator_embed_dim=translator_embed_dim,
            translator_embed_act_list=translator_embed_act_list,
        )
        self.A_translator = Single_Translator(
            translator_input_dim=translator_input_dim_a,
            translator_embed_dim=translator_embed_dim,
            translator_embed_act_list=translator_embed_act_list,
        )
        self.translator = Translator(
            translator_input_dim_r=translator_input_dim_r,
            translator_input_dim_a=translator_input_dim_a,
            translator_embed_dim=translator_embed_dim,
            translator_embed_act_list=translator_embed_act_list,
        )
        discriminator_dim_list_R.append(1)
        discriminator_dim_list_A.append(1)
        self.discriminator_R = NetBlock(
            nlayer=discriminator_nlayer,
            dim_list=discriminator_dim_list_R,
            act_list=discriminator_act_list,
            dropout_rate=0,
            noise_rate=0,
        )
        self.discriminator_A = NetBlock(
            nlayer=discriminator_nlayer,
            dim_list=discriminator_dim_list_A,
            act_list=discriminator_act_list,
            dropout_rate=0,
            noise_rate=0,
        )
        if torch.cuda.is_available():
            self.RNA_encoder = self.RNA_encoder.cuda()
            self.RNA_decoder = self.RNA_decoder.cuda()
            self.ATAC_encoder = self.ATAC_encoder.cuda()
            self.ATAC_decoder = self.ATAC_decoder.cuda()
            self.R_translator = self.R_translator.cuda()
            self.A_translator = self.A_translator.cuda()
            self.translator = self.translator.cuda()
            self.discriminator_R = self.discriminator_R.cuda()
            self.discriminator_A = self.discriminator_A.cuda()
        self.is_train_finished = False
        self.RNA_data_obs = RNA_data.obs
        self.ATAC_data_obs = ATAC_data.obs
        self.RNA_data_var = RNA_data.var
        self.ATAC_data_var = RNA_data.var
        self.RNA_data = RNA_data.X.toarray()
        self.ATAC_data = ATAC_data.X.toarray()
        self.num_workers = 0
