"""Classification, cluster-structure and representation-redundancy metrics."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def classification_metrics(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           n_classes: int = 10) -> dict:
    """Computes accuracy, macro F1, per-class F1 and the confusion matrix.

    Args:
        y_true: True class labels.
        y_pred: Predicted class labels.
        n_classes: Number of classes, labelled 0 to n_classes - 1.

    Returns:
        A dict with keys "accuracy", "macro_f1", "per_class_f1" and
        "confusion".
    """
    return {
        "accuracy":
            accuracy_score(y_true, y_pred),
        "macro_f1":
            f1_score(y_true, y_pred, average="macro"),
        "per_class_f1":
            f1_score(y_true, y_pred, average=None, labels=np.arange(n_classes)),
        "confusion":
            confusion_matrix(y_true, y_pred, labels=np.arange(n_classes)),
    }


def knn_graph(x: np.ndarray, k: int, metric: str = "cosine") -> sp.csr_matrix:
    """Builds a symmetric unweighted k-nearest-neighbour graph.

    Args:
        x: Samples of shape (N, D).
        k: Number of neighbours per sample, not counting the sample itself.
        metric: Distance metric passed to NearestNeighbors.

    Returns:
        A sparse (N, N) CSR adjacency matrix with W_ij = 1 if i is among the
        k nearest neighbours of j or j is among those of i, and 0 otherwise.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(x)
    _, ind = nn.kneighbors(x)
    n = len(x)
    rows = np.repeat(np.arange(n), k)
    cols = ind[:, 1:].reshape(-1)  # Column 0 is the sample itself.
    w = sp.csr_matrix((np.ones_like(rows, dtype=np.float64), (rows, cols)),
                      shape=(n, n))
    w = ((w + w.T) > 0).astype(np.float64)
    return w.tocsr()


def laplacian_score(x: np.ndarray,
                    y: np.ndarray,
                    k: int = 10,
                    metric: str = "cosine") -> float:
    """Computes the Laplacian score of the samples, averaged over classes.

    For the indicator vector f_c of class c, the score is
    LS_c = f~^T L f~ / f~^T D f~, where f~ is f_c centred under the degree
    weights. The method follows He et al., 2005. Lower is better: few
    k-NN edges cross class boundaries.

    Args:
        x: Samples of shape (N, D).
        y: Class label of each sample.
        k: Number of neighbours for the k-NN graph.
        metric: Distance metric for the k-NN graph.

    Returns:
        The mean Laplacian score over the classes present in y.
    """
    w = knn_graph(x, k, metric)
    d = np.asarray(w.sum(axis=1)).ravel()
    lap = sp.diags(d) - w
    scores = []
    for c in np.unique(y):
        f = (y == c).astype(np.float64)
        f_t = f - (f @ d) / d.sum()
        num = f_t @ (lap @ f_t)
        den = f_t @ (d * f_t)
        scores.append(num / den)
    return float(np.mean(scores))


def cluster_metrics(emb: np.ndarray,
                    y: np.ndarray,
                    k: int = 10,
                    metric: str = "cosine") -> dict:
    """Computes the silhouette score and Laplacian score of embeddings.

    Args:
        emb: Embeddings of shape (N, D).
        y: Class label of each embedding.
        k: Number of neighbours for the Laplacian score.
        metric: Distance metric. With "cosine", the embeddings are
            L2-normalised first.

    Returns:
        A dict with keys "silhouette" and "laplacian".
    """
    e = normalize(emb) if metric == "cosine" else emb
    return {
        "silhouette": float(silhouette_score(e, y, metric=metric)),
        "laplacian": laplacian_score(e, y, k=k, metric=metric)
    }


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Computes linear CKA between two representations.

    See Kornblith et al., 2019.

    Args:
        x: Representations of shape (n, d1).
        y: Representations of shape (n, d2), for the same n samples.

    Returns:
        The linear CKA similarity between x and y.
    """
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    hsic = np.linalg.norm(x.T @ y, "fro")**2
    return float(
        hsic /
        (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))


def mean_abs_cross_pcc(x: np.ndarray, y: np.ndarray) -> float:
    """Computes the mean absolute Pearson correlation between two representations.

    Constant (dead) dimensions are excluded before the correlations are
    computed.

    Args:
        x: Representations of shape (n, d1).
        y: Representations of shape (n, d2), for the same n samples.

    Returns:
        The mean of |r| over all pairs of a dimension of x and a dimension
        of y that are not constant.
    """
    x = x[:, x.std(0) > 1e-8]
    y = y[:, y.std(0) > 1e-8]
    xs = (x - x.mean(0)) / x.std(0)
    ys = (y - y.mean(0)) / y.std(0)
    r = xs.T @ ys / len(x)
    return float(np.abs(r).mean())


def mean_pca_mi(x: np.ndarray,
                y: np.ndarray,
                n_components: int = 16,
                n_neighbors: int = 3,
                seed: int = 42) -> float:
    """Computes the mean mutual information between two PCA representations.

    Each of the top n_components PCA components of y is compared with the
    top n_components PCA components of x, using the Kraskov k-NN estimator.

    Args:
        x: Representations of shape (n, d1).
        y: Representations of shape (n, d2), for the same n samples.
        n_components: Number of PCA components kept for each input.
        n_neighbors: Number of neighbours used by the MI estimator.
        seed: Random state for PCA and the MI estimator.

    Returns:
        The mean mutual information in nats.
    """
    px = PCA(n_components, random_state=seed).fit_transform(x)
    py = PCA(n_components, random_state=seed).fit_transform(y)
    mis = [
        mutual_info_regression(px,
                               py[:, j],
                               n_neighbors=n_neighbors,
                               random_state=seed) for j in range(n_components)
    ]
    return float(np.mean(mis))


def error_overlap(y: np.ndarray, pred_a: np.ndarray,
                  pred_b: np.ndarray) -> dict:
    """Measures how the errors of two classifiers overlap.

    Args:
        y: True class labels.
        pred_a: Predictions of the first classifier (1D).
        pred_b: Predictions of the second classifier (2D).

    Returns:
        A dict with the fraction of samples in each case: "Both_Correct",
        "Only_1D_Correct", "Only_2D_Correct" and "Both_Wrong".
    """
    a, b = pred_a == y, pred_b == y
    return {
        "Both_Correct": float(np.mean(a & b)),
        "Only_1D_Correct": float(np.mean(a & ~b)),
        "Only_2D_Correct": float(np.mean(~a & b)),
        "Both_Wrong": float(np.mean(~a & ~b))
    }
