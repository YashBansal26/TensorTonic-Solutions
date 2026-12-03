import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    data = np.asarray(X, dtype=np.float64)
    n_samples = data.shape[0]

    centered = data - np.mean(data,axis=0, keepdims = True)

    cov = (centered.T @ centered) / (n_samples - 1)
    return cov