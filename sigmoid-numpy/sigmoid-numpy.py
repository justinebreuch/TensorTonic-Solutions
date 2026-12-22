import numpy as np

def sigmoid(x):
    """
    Vectorized sigmoid function.
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x > 0
    out[positive] = 1/(1+np.exp(-x[positive]))

    e_negative = np.exp(x[~positive])
    out[~positive] = e_negative / (1 + e_negative)
    return out
