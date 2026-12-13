# SPDX-License-Identifier: MIT
# Copyright (c) 2023 BioX-NKU. Source attribution: src/NOTICE.md.
"""Paired and single-modality mini-batch adapters."""
import torch
from torch.utils.data import Dataset


class RNA_ATAC_dataset(Dataset):

    def __init__(self, R_data, A_data, id_list_r, id_list_a):
        self.RNA_dataset = R_data
        self.ATAC_dataset = A_data
        self.id_list_r = id_list_r
        self.id_list_a = id_list_a
        self.r_count = len(self.id_list_r)
        self.a_count = len(self.id_list_a)

    def __len__(self):
        return self.r_count

    def __getitem__(self, idx):
        RNA_x = self.RNA_dataset[self.id_list_r[idx], :]
        ATAC_x = self.ATAC_dataset[self.id_list_a[idx], :]
        RNA_x = torch.from_numpy(RNA_x)
        ATAC_x = torch.from_numpy(ATAC_x)
        sample = torch.cat([RNA_x, ATAC_x])
        return sample


class Single_omics_dataset(Dataset):

    def __init__(self, data, id_list):
        self.dataset = data
        self.id_list = id_list

    def __len__(self):
        return len(self.id_list)

    def __getitem__(self, idx):
        x = self.dataset[self.id_list[idx], :]
        x = torch.from_numpy(x)
        return x
