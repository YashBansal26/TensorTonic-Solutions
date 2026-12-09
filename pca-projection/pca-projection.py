import numpy as np


def pca_projection(X: list, k: int) -> list:
    """Returns the centered data projected onto the top k components."""
    X_arr = np.asarray(X, dtype=float)
    n = X_arr.shape[0]

    # 1. Center the data by subtracting feature (column) means
    mean = np.mean(X_arr, axis=0)
    X_c = X_arr - mean

    # 2. Compute d x d sample covariance matrix (divide by n - 1)
    cov_matrix = (X_c.T @ X_c) / (n - 1)

    # 3. Compute eigenvalues and eigenvectors for symmetric matrix,
    # then sort by eigenvalue in descending order
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    top_k_eigenvectors = eigenvectors[:, sorted_indices[:k]]

    # 4. Project centered data onto top-k principal components: X_c @ W
    projected = X_c @ top_k_eigenvectors

    return projected.tolist()