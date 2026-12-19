import numpy as np
from person1 import relu_derivative, sigmoid_derivative

# Backpropagation
def backward(cache, y_true, weights, activation="relu"):

    L = len(weights)
    m = y_true.shape[0]
    grads = []
    A_output = cache["A"][L]
    dZ = (A_output - y_true) / m

    for l in reversed(range(L)):
        A_prev = cache["A"][l]
        dW = np.dot(A_prev.T, dZ)
        db = np.sum(dZ, axis=0, keepdims=True)

        grads.insert(0, {
            "dW": dW,
            "db": db
        })

        if l > 0:

            dA_prev = np.dot(dZ, weights[l].T)

            Z_prev = cache["Z"][l - 1]
            if activation == "relu":
                dZ = dA_prev * relu_derivative(Z_prev)

            elif activation == "sigmoid":
                dZ = dA_prev * sigmoid_derivative(Z_prev)

    return grads


def update_parameters(weights, biases, grads, learning_rate):

    for l in range(len(weights)):

        weights[l] -= learning_rate * grads[l]["dW"]

        biases[l] -= learning_rate * grads[l]["db"]

    return weights, biases
