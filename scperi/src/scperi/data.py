"""Shared five-fold partitions and training-only predictive feature statistics."""
import random
import numpy as np
from scipy import sparse

def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)

def first_fold_split(n_cells, seed=19191):
    """First fixed random-cell split: approximately 64%/16%/20%."""
    if n_cells < 15:
        raise ValueError("At least 15 cells are required.")
    order = list(range(n_cells))
    random.Random(seed).shuffle(order)
    nt, nv = int(.2*n_cells), int(.16*n_cells)
    return dict(train=np.asarray(order[nt+nv:], dtype=np.int64),
                validation=np.asarray(order[nt:nt+nv], dtype=np.int64),
                test=np.asarray(order[:nt], dtype=np.int64))

def validate_split(split, n_cells):
    groups = []
    for k in ("train", "validation", "test"):
        original = np.asarray(split[k])
        if not np.issubdtype(original.dtype, np.integer) or original.ndim != 1:
            raise ValueError(f"{k} indices must be a one-dimensional integer array")
        ids = original.astype(np.int64)
        if len(ids) < 2 or len(np.unique(ids)) != len(ids) or ids.min()<0 or ids.max()>=n_cells:
            raise ValueError(f"Invalid {k} indices")
        groups.append(ids)
    if len(np.unique(np.concatenate(groups))) != sum(map(len, groups)):
        raise ValueError("Training, validation and test sets must be disjoint")
    return dict(zip(("train", "validation", "test"), groups))

def fit_statistics(rna, adt, train_ids):
    """Fit on paired training cells; annotations are never read.

    Panels rank absolute covariance divided by floored training standard
    deviations. The RNA floor is max(0.05 * median(gene SD), 1e-4);
    the protein SD floor is 1e-4. This attenuates low-variance genes
    and is not identical to ranking absolute Pearson correlations.
    """
    ids = np.asarray(train_ids, dtype=np.int64)
    mask = ~np.asarray(adt.var["is_control"], dtype=bool) if "is_control" in adt.var else np.ones(adt.n_vars, bool)
    if rna.n_vars < 64 or not mask.any():
        raise ValueError("Need at least 64 RNA features and one biological protein.")
    y = dense(adt.X[ids])[:, mask].astype("float64")
    center = y.mean(0)
    variance = y.var(0)
    scale = np.sqrt(np.maximum(variance, max(float(np.median(variance))*.01, 1e-4)))
    stats = dict(center=center.astype("float32"), scale=scale.astype("float32"),
        weights=np.ones(len(center), dtype="float32"), mask=mask, train_ids=ids,
        knots=np.quantile(y, [.1, .5, .9], axis=0).T.astype("float32"))
    x = dense(rna.X[ids]).astype("float64")
    mu, sd = x.mean(0), x.std(0)
    sd = np.maximum(sd, max(float(np.median(sd))*.05, 1e-4))
    x -= mu
    x /= sd
    yz = (y-y.mean(0))/np.maximum(y.std(0), 1e-4)
    corr = x.T@yz/len(ids)
    rank = np.argsort(-np.abs(corr), axis=0, kind="stable")[:64].T.copy()
    recipe = dict(gene_mean=mu.astype("float32"), gene_scale=sd.astype("float32"), selected_genes=rank)
    return stats, recipe
