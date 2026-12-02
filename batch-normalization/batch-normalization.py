import numpy as np

def batch_norm_forward(x, gamma, beta, eps=1e-5):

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