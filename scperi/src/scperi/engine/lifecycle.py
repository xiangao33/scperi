# SPDX-License-Identifier: MIT
# Copyright (c) 2023 BioX-NKU. Source attribution: src/NOTICE.md.
"""Model modes and component state persistence."""
import torch


class ModelLifecycle:

    def set_train(self):
        self.RNA_encoder.train()
        self.RNA_decoder.train()
        self.ATAC_encoder.train()
        self.ATAC_decoder.train()
        self.R_translator.train()
        self.A_translator.train()
        self.translator.train()
        self.discriminator_R.train()
        self.discriminator_A.train()

    def set_eval(self):
        self.RNA_encoder.eval()
        self.RNA_decoder.eval()
        self.ATAC_encoder.eval()
        self.ATAC_decoder.eval()
        self.R_translator.eval()
        self.A_translator.eval()
        self.translator.eval()
        self.discriminator_R.eval()
        self.discriminator_A.eval()

    def save_model_dict(self, output_path):
        torch.save(self.RNA_encoder.state_dict(), output_path + "/model/RNA_encoder.pt")
        torch.save(self.ATAC_encoder.state_dict(), output_path + "/model/ATAC_encoder.pt")
        torch.save(self.RNA_decoder.state_dict(), output_path + "/model/RNA_decoder.pt")
        torch.save(self.ATAC_decoder.state_dict(), output_path + "/model/ATAC_decoder.pt")
        torch.save(self.R_translator.state_dict(), output_path + "/model/R_translator.pt")
        torch.save(self.A_translator.state_dict(), output_path + "/model/A_translator.pt")
        torch.save(self.translator.state_dict(), output_path + "/model/translator.pt")
        torch.save(self.discriminator_A.state_dict(), output_path + "/model/discriminator_A.pt")
        torch.save(self.discriminator_R.state_dict(), output_path + "/model/discriminator_R.pt")
