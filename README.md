# scPERI

Protein-specific Predictive Feature Sets with Residual Interaction for Single-cell Protein Expression Prediction.

## Installation

Linux, an NVIDIA GPU, Python 3.9.12 and PyTorch 1.12.1+cu116 are required.

```bash
conda create -n scperi python=3.9.12 pip=24.0 -y
conda activate scperi
python -m pip install torch==1.12.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r requirements.txt
python -m ipykernel install --user --name scperi --display-name "Python (scperi)"
jupyter notebook
```

Run these commands from the repository root and select the **Python (scperi)** notebook kernel. No package installation with `pip install -e .` is needed; the tutorials import the local `src/` directory.

## Tutorials

- [Unlabeled data](tutorials/01_unlabeled.ipynb): train, predict, compute **PCC**.
- [Labeled data](tutorials/02_labeled.ipynb): train, predict, compute **PCC and ARI**.

Both run the **first fold only**, with approximately 64%/16%/20% training/validation/test cells. Split seed: 19191; training seed: 19193. Edit the input paths and GPU number. Use a new output directory when rerunning.

Provide preprocessed paired RNA and ADT AnnData files with matching cell barcodes and order. RNA must be normalized, log-transformed and feature-selected (at least 64 genes); ADT must use the intended CLR convention. The notebooks do not perform raw-data preprocessing. Optional boolean `adt.var['is_control']` marks controls. The labeled tutorial uses released `adt.obs['cell_type']` labels for evaluation only.

Predictions are saved as `predicted_adt.h5ad`, together with model checkpoints, fitted statistics and split indices. RNA-only inference after training requires matching RNA feature names, order and preprocessing. Target proteins must have paired training measurements.

PCC is averaged over test cells after correlating biological proteins within each cell. ARI uses KMeans on predicted ADT with real training ADT means/scales, seed 19193 and n_init=20. Fixed model settings: 64 selected genes, bypass gain 1.0, bounded interaction strength 0.05. Training budgets: 100/100 pretraining epochs and at most 200 joint epochs, batch size 64, validation patience 50.
