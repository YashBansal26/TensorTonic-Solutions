import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    x_arr = np.asarray(x)
    p_val = float(p)
    pmf = np.where(x_arr == 1, p_val, 1.0 - p_val)
    mean = p_val
    variance = p_val * (1.0 - p_val)
    return {
        "pmf": pmf,
        "mean": mean,
        "variance": variance,
    }