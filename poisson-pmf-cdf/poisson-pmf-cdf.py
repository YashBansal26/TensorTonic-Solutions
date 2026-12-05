import math

def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    if lam <= 0:
        raise ValueError("lam must be greater than 0")
    if k < 0:
        raise ValueError("k must be a non-negative integer")

    pmf = (lam**k * math.exp(-lam)) / math.factorial(k)

    cdf = 0.0
    for i in range(k+1):
        cdf += (lam**i *math.exp(-lam)) / math.factorial(i)

    return {"pmf" : pmf, "cdf": cdf}