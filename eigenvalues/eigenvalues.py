import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    vals = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    return np.sort(vals.real).astype(float)