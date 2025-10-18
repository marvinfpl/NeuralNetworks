import numpy as np

class DenseLayer():
    def __init__(self, n_neurons, n_inputs):
        self.n_neurons = n_neurons
        self.n_inputs = n_inputs

        self.weights = np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
        self.output = None

    def forward(self, input):
        self.output = np.dot(input, self.weights) + self.biases

    def backward(self, input):
        pass

class DropoutLayer():
    pass

# Activation Functions

class ReLUActivation():
    def __init__(self):
        self.output = None

    def forward(self, input):
        self.output = np.maximum(0, input)

class SigmoidActivation():
    def __init__(self):
        self.output = None

    def forward(self, input):
        self.output = 1 / (1 + np.exp(-input))

"""
Future Activation Functions

class LeakyReLUActivation():
    pass

class ELUActivation():
    pass

class TanhActivation():
    pass
"""

# Decision Function

class Softmax():
    def __init__(self):
        self.output = None

    def forward(self, input):
        exp_values = np.exp(input - np.max(input, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)


class Sigmoid():
    def __init__(self):
        self.output = None

    def forward(self, input):
        self.output = 1 / (1 + np.exp(-input))

class Linear():
    def __init__(self):
        self.output = None

    def forward(self, input):
        self.output = input



"""
Future Decision Functions

class Tanh():
    def __init__(self):
        pass
"""