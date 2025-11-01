import numpy as np

from layers import DenseLayer

class GradientDescent():
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.iter = 0

    def update(self, layer: DenseLayer):
        layer.weights = layer.weights - self.learning_rate * layer.dweights
        layer.biases = layer.biases - self.learning_rate * layer.dbiases
        self.iter += 1

class StochasticGradientDescent():
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.iter = 0

    def update(self, layer: DenseLayer):
        layer.weights = layer.weights - self.learning_rate * layer.dweights
        layer.biases = layer.biases - self.learning_rate * layer.dbiases
        self.iter += 1

class AdaGrad():
    def __init__(self, learning_rate=0.01, eps=1e-7):
        self.learning_rate = learning_rate
        self.eps = eps

        self.iter = 0
        self.accum = {}

    def update(self, layer: DenseLayer):
        if layer not in self.accum:
            self.accum[layer] = {
                'dweights': np.zeros_like(layer.dweights),
                'dbiases': np.zeros_like(layer.dbiases),
            }
            
        self.accum[layer]['dweights'] += layer.dweights ** 2
        self.accum[layer]['dbiases'] += layer.dbiases ** 2
        layer.weights = layer.weights - self.learning_rate / (np.sqrt(self.accum[layer]['dweights']+ self.eps)) * layer.dweights
        layer.biases = layer.biases - self.learning_rate / (np.sqrt(self.accum[layer]['dbiases']+ self.eps)) * layer.dbiases
        self.iter += 1

class RMSProp():
    def __init__(self, learning_rate=0.01, eps=1e-7, rho=0.9):
        self.learning_rate = learning_rate
        self.eps = eps
        self.rho = rho

        self.iter = 0
        self.gradient_mean_squared = {}

    def update(self, layer: DenseLayer):
        if layer not in self.gradient_mean_squared:
            self.gradient_mean_squared[layer] = {
                'dweights': np.zeros_like(layer.dweights),
                'dbiases': np.zeros_like(layer.dbiases),
            }
        self.gradient_mean_squared[layer]['dweights'] = self.gradient_mean_squared[layer]['dweights'] * self.rho + (1 - self.rho) * layer.dweights**2
        self.gradient_mean_squared[layer]['dbiases'] = self.gradient_mean_squared[layer]['dbiases'] * self.rho + (1 - self.rho) * layer.dbiases**2
        layer.weights = layer.weights - self.learning_rate / (np.sqrt(self.gradient_mean_squared[layer]['dweights'] + self.eps)) * layer.dweights
        layer.biases = layer.biases - self.learning_rate / (np.sqrt(self.gradient_mean_squared[layer]['dbiases'] + self.eps)) * layer.dbiases
        self.iter += 1

class Adam():
    def __init__(self, learning_rate=0.001, eps=1e-7, beta1=0.9, beta2=0.999):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.iter = {}

        self.m = {}  # mean gradients
        self.v = {}  # mean squared gradients

    def update(self, layer: DenseLayer):
        if layer not in self.m:
            self.m[layer] = {
                'dweights': np.zeros_like(layer.dweights),
                'dbiases': np.zeros_like(layer.dbiases)
            }
            self.v[layer] = {
                'dweights': np.zeros_like(layer.dweights),
                'dbiases': np.zeros_like(layer.dbiases)
            }
            self.iter[layer] = 0

        self.iter[layer] += 1
        t = self.iter[layer]

        self.m[layer]['dweights'] = self.beta1 * self.m[layer]['dweights'] + (1 - self.beta1) * layer.dweights
        self.m[layer]['dbiases'] = self.beta1 * self.m[layer]['dbiases'] + (1 - self.beta1) * layer.dbiases

        self.v[layer]['dweights'] = self.beta2 * self.v[layer]['dweights'] + (1 - self.beta2) * (layer.dweights ** 2)
        self.v[layer]['dbiases'] = self.beta2 * self.v[layer]['dbiases'] + (1 - self.beta2) * (layer.dbiases ** 2)

        m_hat_w = self.m[layer]['dweights'] / (1 - self.beta1 ** t)
        m_hat_b = self.m[layer]['dbiases'] / (1 - self.beta1 ** t)
        v_hat_w = self.v[layer]['dweights'] / (1 - self.beta2 ** t)
        v_hat_b = self.v[layer]['dbiases'] / (1 - self.beta2 ** t)

        layer.weights = layer.weights - self.learning_rate * m_hat_w / (np.sqrt(v_hat_w) + self.eps)
        layer.biases = layer.biases - self.learning_rate * m_hat_b / (np.sqrt(v_hat_b) + self.eps)