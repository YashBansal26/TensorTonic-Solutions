import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    arr = np.asarray(X, dtype=float)

    n = arr.shape[0]
    centered = arr - np.mean(arr, axis=0)

    cov = (centered.T @ centered) / (n - 1)
    std = np.sqrt(np.diag(cov))
    denominator = np.outer(std, std)

    R = np.full(cov.shape, np.nan)
    np.divide(cov, denominator, out=R, where=denominator != 0)

    return R