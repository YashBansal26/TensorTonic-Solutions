import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    n = len(A)
    m = len(A[0])

    sample = np.asarray(A)
    out = np.empty((m,n), dtype = sample.dtype)

    for i in range(n):
        for j in range(m):
            out[j,i] = A[i][j]

    return out