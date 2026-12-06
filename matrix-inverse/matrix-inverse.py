import numpy as np


def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    M = np.array(A, dtype=float)
    n = M.shape[0]

    aug = np.concatenate((M, np.eye(n, dtype=float)), axis=1)

    for col in range(n):

        pivot_row = col + int(np.argmax(np.abs(aug[col:, col])))
        pivot_val = aug[pivot_row, col]

        if abs(pivot_val) < 1e-12:
            return None

        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        aug[col] = aug[col] / aug[col, col]

        for r in range(n):
            if r != col:
                factor = aug[r, col]
                if factor != 0.0:
                    aug[r] = aug[r] - factor * aug[col]

    return aug[:, n:]