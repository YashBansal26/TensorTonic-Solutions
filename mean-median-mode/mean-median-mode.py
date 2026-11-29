from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    mean = float(np.mean(x))
    median = float(np.median(x))

    count = Counter(x)
    max_freq = max(count.values())
    mode = float(min(val for val, freq in count.items() if freq == max_freq))

    return {
        "mean": mean,
        "median": median,
        "mode": mode
    }