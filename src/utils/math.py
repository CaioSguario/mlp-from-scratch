import numpy as np

def sigmoid(x):
    return np.exp(np.minimum(x,0)) / (1 + np.exp(-np.abs(x)))

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / exp_x.sum(axis=1, keepdims=True)

def relu(x):
    return np.maximum(0, x)
