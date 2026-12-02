import numpy as np
import math

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """

    x = np.asarray(x)
    gamma = np.asarray(gamma)
    beta = np.asarray(beta)

    if x.ndim == 2:
        axis = (0,)
        shape = (1, -1)

    elif x.ndim == 4:
        axis = (0, 2, 3)
        shape = (1, -1, 1, 1)


    mean = np.mean(x, axis=axis, keepdims=True)
    var = np.var(x, axis=axis, keepdims=True)

    x_hat = (x - mean) / np.sqrt(var + eps)

    gamma = gamma.reshape(shape)
    beta = beta.reshape(shape)

    return gamma * x_hat + beta