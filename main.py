import numpy as np
from nnfs.datasets import spiral_data

from layers import DenseLayer, ReLUActivation, Sigmoid


X, y = spiral_data(samples=1000, classes=3)

dense1 = DenseLayer(n_neurons=32, n_inputs=X.shape[1])
activation1 = ReLUActivation()
dense2 = DenseLayer(n_neurons=64, n_inputs=32)
activation2 = ReLUActivation()
decision = Sigmoid()

dense1.forward(X)
activation1.forward(dense1.output)
dense2.forward(activation1.output)
activation2.forward(dense2.output)
decision.forward(activation2.output)
print(f'Decision Output: {decision.output} \n')