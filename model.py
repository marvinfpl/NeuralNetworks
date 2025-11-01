import numpy as np
import pickle
from layers import DenseLayer

class Model():
    def __init__(self, batch_size=32, epochs=1000):
        self.batch_size = batch_size
        self.epochs = epochs
        self.config = {
            'optimizer': None,
            'loss': None,
            'metrics': None,
        }
        self.layers = []

    def add_layer(self, n_neurons, n_inputs, activation):
        layer = {
            "dense": DenseLayer(n_neurons, n_inputs),
            "activation": activation(),
                }
        self.layers.append(layer)

    def fit(self, X_train, y_train, X_val, y_val, verbose=False):
        if self.config['loss'] is None or self.config['metrics'] is None or self.config['optimizer'] is None:
            raise ValueError("Compile before fitting the model")

        for epoch in range(self.epochs):
            idx = np.random.choice(len(X_train), self.batch_size, replace=True)
            sample_X, sample_y = X_train[idx], y_train[idx]
            
            output = sample_X
            for layer in self.layers:
                layer['dense'].forward(output)
                layer['activation'].forward(layer['dense'].output)
                output = layer['activation'].output
            y_pred = output

            loss = self.config['loss'].forward(sample_y, y_pred)

            self.config['loss'].backward(sample_y, y_pred)
            grad = self.config['loss'].dinput

            for idx in reversed(range(len(self.layers))):
                layer = self.layers[idx]
                layer['activation'].backward(grad)
                layer['dense'].backward(layer['activation'].dinput)
                grad = layer['dense'].dinput

                self.config['optimizer'].update(layer['dense'])
            
            if verbose:
                if epoch % 20 == 0:
                    print(f"epoch: {epoch}, training accuracy: {self.config['metrics'].calculate(sample_y, y_pred):.3f}, training loss: {loss:.3f}")
                    y_pred = self.predict(X_val)
                    print(f"validation accuracy: {self.config['metrics'].calculate(y_val, y_pred):.3f}, validation loss: {self.config['loss'].forward(y_val, y_pred):.3f}")

    def predict(self, X):
        output = X
        for idx, layer in enumerate(self.layers):
            if idx == (len(self.layers)-1):
                layer['dense'].forward(output)
                output = layer['activation'].predict(layer['dense'].output)
            else:
                layer['dense'].forward(output)
                layer['activation'].forward(layer['dense'].output)
                output = layer['activation'].output
        return output

    def compile(self, optimizer, loss, metrics):
        self.config['optimizer'] = optimizer()
        self.config['loss'] = loss()
        self.config['metrics'] = metrics()

# Savings

    def save_model(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load_model(path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
            return model
           
    def save_parameters(self, path):
        with open(path, "wb") as f:
            for layer in self.layers:
                pickle.dump(layer.weights, f)
                pickle.dump(layer.biases, f)

    def load_parameters(self, path):
        with open(path, "rb") as f:
            for layer in self.layers:
                layer.weights = pickle.load(f)
                layer.biases = pickle.load(f)