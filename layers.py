import numpy as np

class DenseLayer():
    def __init__(self, n_neurons, n_inputs,):
        self.n_neurons = n_neurons
        self.n_inputs = n_inputs

        self.weights = np.random.randn(n_inputs, n_neurons) #try different types of initialization
        self.biases = np.zeros((1, n_neurons))
        self.dweights = None
        self.dbiases = None

        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, input):
        self.input = input
        self.output = np.dot(input, self.weights) + self.biases

    def backward(self, dvalues):
        self.dweights = np.dot(self.input.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinput = np.dot(dvalues, self.weights.T)

class DropoutLayer():
    def __init__(self, rate=0.2):
        self.rate = rate
        self.mask = None

        self.output = None
        self.input = None
        self.dinput = None

    def forward(self, input, training=True):
        if training:
            self.mask = (np.random.rand(*input.shape) > self.rate).astype(np.float32)
            self.output = input * self.mask / (1.0 - self.rate)
        else:
            self.input = input.copy()
            self.output = input.copy()
    
    def backward(self, dvalues):
        self.dinput = dvalues * self.mask / (1.0 - self.rate)

# Activation Functions

class ReLUActivation():
    def __init__(self):
        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, input):
        self.input = input
        self.output = np.maximum(0, input)

    def backward(self, dvalues):
        self.dinput = dvalues.copy()
        self.dinput[self.input <= 0] = 0

class LeakyReLU:
    def __init__(self):
        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, input):
        self.input = input
        self.output = np.where(input > 0, input, 0.01 * input)

    def backward(self, dvalues):
        self.dinput = dvalues.copy()
        self.dinput[self.input < 0] *= 0.01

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

class SoftmaxActivation():
    def __init__(self):
        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, input):
        self.input = input
        exp_values = np.exp(input - np.max(input, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def backward(self, dvalues, y_true):
        samples = len(y_true)
        self.dinput = dvalues.copy()
        self.dinput[range(samples), y_true] -= 1
        self.dinput /= samples

    def predict(self, input):
        exp_values = np.exp(input - np.max(input, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

class SigmoidActivation():
    def __init__(self):
        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, input):
        self.input = input
        self.output = 1 / (1 + np.exp(-input))

    def backward(self, dvalues):
        self.dinput = dvalues * (self.output * (1 - self.output))

    def predict(self, input):
        result = 1 / (1 + np.exp(-input))
        return np.where(result >= 0.5, 1, 0)

class LinearActivation():
    def __init__(self):
        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, input):
        self.input = input
        self.output = input

    def backward(self, dvalues):
        self.dinput = dvalues.copy()

    def predict(self, input):
        return input

#Future Decision Functions

class Tanh():
    def __init__(self):
        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, input):
        self.input = input.copy()
        self.output = np.tanh(input)

    def backward(self, dvalues):
        self.dinput = 1 - (np.tanh(dvalues))**2