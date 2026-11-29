import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    arr = np.asarray(x, dtype = float)
    mean = np.mean(x)
    centered = arr - mean

    variance = float(np.sum(centered ** 2) / (arr.size - 1))

    st_dev = float(np.sqrt(variance))

    return {
        "variance" : variance,
        "standard_deviation" : st_dev
    }