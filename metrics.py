import numpy as np

# Loss Functions

class Loss():
    def __init__(self):
        pass

    def calculate(self, y_true, y_pred):
        loss = self.forward(y_true, y_pred)
        return np.mean(loss)

# Regression Cost Functions

class MeanSquaredError(Loss):
    def __init__(self):
        self.dinput = None

    def forward(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2, axis=-1)
    
    def backward(self, y_true, y_pred):
        n = y_true.shape[0]
        self.dinput = 2*(y_pred - y_true) / n

class MeanAbsoluteError(Loss):
    def __init__(self):
        self.dinput = None

    def forward(self, y_true, y_pred):
        return np.mean(np.absolute(y_true - y_pred), axis=-1)
    
    def backward(self, y_true, y_pred):
        n = y_true.shape[0]
        self.dinput = np.sign(y_pred - y_true) / n

class Huber(Loss):
    pass

# Classification Cost Functions

class BinaryCrossEntropy(Loss): # for sigmoid function
    def __init__(self):
        self.dinput = None

    def forward(self, y_true, y_pred):
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7) 
        return -np.mean((y_true * np.log(y_pred_clipped) + (1 - y_true) * np.log(1 - y_pred_clipped)))
    
    def backward(self, y_true, y_pred):
        n = y_true.shape[0]
        self.dinput = (y_pred - y_true) / n

class CategoricalCrossEntropy(Loss): # for softmax function
    def __init__(self):
        self.dinput = None

    def forward(self, y_true, y_pred):
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
        confidence = y_pred_clipped[range(len(y_pred)), y_true]
        return -np.mean(np.log(confidence))
    
    def backward(self, y_true, y_pred):
        n = y_true.shape[0]
        self.dinput = - (y_pred - y_true) / n

# Prediction Metrics

class Accuracy:
    def __init__(self):
        self.accumulated_sum = 0
        self.accumulated_count = 0

    def calculate(self, y_true, y_pred):
        comparison = self.compare(y_true, y_pred)
        accuracy = np.mean(comparison)
        self.accumulated_count += len(comparison)
        self.accumulated_sum += np.sum(comparison)
        return accuracy

    def new_pass(self):
        self.accumulated_sum = 0
        self.accumulated_count = 0

class AccuracyCategorical(Accuracy):
    def __init__(self):
        super().__init__()

    def compare(self, y_pred, y_true):
        if y_pred.ndim > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)

        if y_true.ndim > 1 and y_true.shape[1] > 1:
            y_true = np.argmax(y_true, axis=1)
        return y_pred == y_true
    
class AccuracyBinary:
    def calculate(self, y_true, y_pred):
        predictions = (y_pred > 0.5).astype(int)
        return np.mean(predictions == y_true)