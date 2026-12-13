"""Frozen manuscript architecture and optimization recipe."""
import random
import numpy as np
import torch
from torch import nn
from ._model import PredictiveModel
SEED=19193

def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_model(rna, adt, cls=PredictiveModel):
    p = rna.n_vars; q = adt.n_vars
    return cls(RNA_data=rna, ATAC_data=adt, chrom_list=[], logging_path=None,
        R_encoder_nlayer=2, A_encoder_nlayer=2, R_decoder_nlayer=2, A_decoder_nlayer=2,
        R_encoder_dim_list=[p,256,128], A_encoder_dim_list=[q,128,128],
        R_decoder_dim_list=[128,256,p], A_decoder_dim_list=[128,128,q],
        R_encoder_act_list=[nn.LeakyReLU(),nn.LeakyReLU()],
        A_encoder_act_list=[nn.LeakyReLU(),nn.LeakyReLU()],
        R_decoder_act_list=[nn.LeakyReLU(),nn.LeakyReLU()],
        A_decoder_act_list=[nn.LeakyReLU(),nn.LeakyReLU()],
        translator_embed_dim=128, translator_input_dim_r=128, translator_input_dim_a=128,
        translator_embed_act_list=[nn.LeakyReLU(),nn.LeakyReLU(),nn.LeakyReLU()],
        discriminator_nlayer=1, discriminator_dim_list_R=[128], discriminator_dim_list_A=[128],
        discriminator_act_list=[nn.Sigmoid()], dropout_rate=0.1, R_noise_rate=0.5, A_noise_rate=0)

def train_options(rna, split, output, short=False):
    rk = 20/rna.n_vars; ak=1/150
    return dict(R_encoder_lr=.001,A_encoder_lr=.001,R_decoder_lr=.001,A_decoder_lr=.001,
        R_translator_lr=.001,A_translator_lr=.001,translator_lr=.001,discriminator_lr=.005,
        R2R_pretrain_epoch=1 if short else 100, A2A_pretrain_epoch=1 if short else 100,
        translator_epoch=2 if short else 200,patience=50,batch_size=64,
        lock_encoder_and_decoder=False,r_loss=nn.MSELoss(),a_loss=nn.MSELoss(),d_loss=nn.BCELoss(),
        loss_weight=[1,2,1,rk,ak,rk+ak],train_id_r=split['train'].tolist(),train_id_a=split['train'].tolist(),
        validation_id_r=split['validation'].tolist(),validation_id_a=split['validation'].tolist(),
        output_path=str(output),seed=SEED,kl_mean=True,R_pretrain_kl_warmup=50,A_pretrain_kl_warmup=50,
        translation_kl_warmup=50,load_model=None,logging_path=None)
