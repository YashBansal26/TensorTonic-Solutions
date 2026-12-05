import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """

    arr = np.asarray(x, dtype=float)
    n = arr.size
    mean_x = np.mean(arr)

    centered = arr - mean_x
    std = np.sqrt(np.sum(centered**2) / (n-1))

    if std == 0:
        if mean_x == mu0:
            return 0.0
        return float(np.inf if mean_x > mu0 else -np.inf)


    se = std / np.sqrt(n)
    t_stat = (mean_x - mu0) /se
    return float(t_stat)