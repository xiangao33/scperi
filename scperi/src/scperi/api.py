"""Small fit/save/load/predict API for preprocessed, paired AnnData inputs."""
from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from . import config
from ._model import COMPONENTS, attach_features
from .data import fit_statistics, validate_split, dense

def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("This frozen training backend requires CUDA; select a GPU using CUDA_VISIBLE_DEVICES.")

def paired_inputs(rna, adt):
    if not rna.obs_names.equals(adt.obs_names):
        raise ValueError("RNA and ADT must have identical cell barcodes in identical order.")
    if not rna.obs_names.is_unique or not rna.var_names.is_unique or not adt.var_names.is_unique:
        raise ValueError("Cell and feature names must be unique.")
    rna, adt = rna.copy(), adt.copy()
    for a in (rna, adt):
        a.X = sparse.csr_matrix(a.X, dtype=np.float32)
        if not np.isfinite(a.X.data).all():
            raise ValueError("Input contains nonfinite values.")
    if "is_control" in adt.var and adt.var["is_control"].dtype != bool:
        raise ValueError("ADT var['is_control'] must be boolean, not string labels.")
    return rna, adt

class SCPeri:
    """One model per dataset/fold. Inputs: log-normalized RNA and CLR ADT.

    The caller supplies preprocessing and fixed splits; fit never computes test metrics.
    Model files contain tensors only. Load only trusted checkpoints.
    """
    def fit(self, rna, adt, split, output, *, smoke=False):
        require_gpu()
        torch.set_num_threads(2)
        rna, adt = paired_inputs(rna, adt)
        split = validate_split(split, rna.n_obs)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        stats, recipe = fit_statistics(rna, adt, split["train"])
        self.genes = rna.var_names.astype(str).tolist()
        self.proteins = adt.var_names.astype(str).tolist()
        self.protein_var = adt.var.copy()
        self.stats, self.recipe = stats, recipe
        config.seed_all()
        self._engine = config.make_model(rna, adt)
        attach_features(self._engine, stats, recipe)
        self._engine.train(**config.train_options(rna, split, output, short=smoke))
        np.savez_compressed(output/"split.npz", **split)
        self.save(output, smoke=smoke)
        return self

    def save(self, directory, *, smoke=False):
        directory = Path(directory)
        (directory/"model").mkdir(parents=True, exist_ok=True)
        self._engine.save_model_dict(str(directory))
        np.savez_compressed(directory/"training_statistics.npz", **self.stats)
        np.savez_compressed(directory/"feature_statistics.npz", **self.recipe)
        self.protein_var.to_csv(directory/"protein_metadata.csv")
        metadata = dict(format_version=1, method="scPERI", genes=self.genes, proteins=self.proteins,
            training_seed=19193, top_k=64, interaction_strength=.05, bypass_gain=1.,
            input_space=dict(rna="log-normalized selected RNA features", adt="CLR"), smoke=smoke)
        (directory/"config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        require_gpu()
        directory = Path(directory)
        meta = json.loads((directory/"config.json").read_text(encoding="utf-8"))
        if meta["format_version"] != 1:
            raise ValueError("Unsupported checkpoint format")
        self = cls()
        self.genes, self.proteins = meta["genes"], meta["proteins"]
        with np.load(directory/"training_statistics.npz", allow_pickle=False) as z:
            self.stats = dict(z)
        with np.load(directory/"feature_statistics.npz", allow_pickle=False) as z:
            self.recipe = dict(z)
        self.protein_var = pd.read_csv(directory/"protein_metadata.csv", index_col=0)
        self.protein_var.index = pd.Index(self.proteins)
        dummy_r = ad.AnnData(sparse.csr_matrix((2, len(self.genes)), dtype=np.float32), var=pd.DataFrame(index=self.genes))
        dummy_a = ad.AnnData(sparse.csr_matrix((2, len(self.proteins)), dtype=np.float32), var=self.protein_var.copy())
        # Loading does not perturb the caller's torch RNG streams.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            config.seed_all()
            self._engine = config.make_model(dummy_r, dummy_a)
            attach_features(self._engine, self.stats, self.recipe)
        for name in COMPONENTS:
            getattr(self._engine, name).load_state_dict(torch.load(directory/"model"/(name+".pt"), map_location="cuda"))
        return self

    def predict(self, rna, *, batch_size=256):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if rna.var_names.astype(str).tolist() != self.genes:
            raise ValueError("RNA features must match the training feature names and order exactly.")
        if rna.n_obs == 0:
            raise ValueError("No cells to predict")
        self._engine.set_eval()
        values = []
        with torch.no_grad():
            for start in range(0, rna.n_obs, batch_size):
                x = torch.as_tensor(dense(rna.X[start:start+batch_size]), dtype=torch.float32, device="cuda")
                if not torch.isfinite(x).all():
                    raise ValueError("RNA query contains nonfinite values")
                _, h, _, _ = self._engine.translator.test_model(self._engine.RNA_encoder(x), "RNA")
                base = self._engine.decode_rna(x, h)
                values.append(self._engine.route_head_prediction(x, h, base).cpu().numpy())
        # No clipping, rounding, calibration or expression rescaling.
        return ad.AnnData(sparse.csr_matrix(np.concatenate(values)), obs=rna.obs.copy(), var=self.protein_var.copy())
