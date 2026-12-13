# scPERI

Protein-specific Predictive Feature Sets with Residual Interaction for Single-cell Protein Expression Prediction.

## Installation

Use Linux with an NVIDIA GPU. Run the following commands from the repository root:

```bash
conda create -n scperi python=3.9.12 pip=24.0 -y
conda activate scperi
python -m pip install torch==1.12.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r requirements.txt
python -m ipykernel install --user --name scperi --display-name "Python (scperi)"
jupyter notebook
```

## Tutorials

- [Unlabeled data](tutorials/01_unlabeled.ipynb): training, prediction and **PCC**.
- [Labeled data](tutorials/02_labeled.ipynb): training, prediction, **PCC and ARI**.

Open a notebook and select the **Python (scperi)** kernel. Set the input file paths, GPU number and a new output directory, then run all cells. Both tutorials use the first fold only.

Inputs are preprocessed paired RNA and ADT `.h5ad` files with matching cell barcodes and order: log-normalized selected RNA features and CLR-transformed ADT. The labeled tutorial also requires `adt.obs['cell_type']`. Predictions are saved as `predicted_adt.h5ad` in the output directory.
