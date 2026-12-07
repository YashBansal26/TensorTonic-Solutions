import numpy as np


def bootstrap_mean(
    x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0
) -> dict:
  """Returns a dictionary with bootstrap_mean, lower, and upper."""
  arr = np.asarray(x, dtype=float)
  n = arr.shape[0]

  rng = np.random.default_rng(seed)
    
  idx = rng.integers(0, n, size=(n_bootstrap, n))
  boot_means = arr[idx].mean(axis=1)

  alpha = (1.0 - ci) / 2.0
  lower = float(np.percentile(boot_means, alpha * 100.0))
  upper = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))

  return {
      "bootstrap_mean": float(np.mean(boot_means)),
      "lower": lower,
      "upper": upper,
  }