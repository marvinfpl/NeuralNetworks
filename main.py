from nnfs.datasets import spiral_data

from layers import DenseLayer, LeakyReLU, SigmoidActivation
from metrics import BinaryCrossEntropy, AccuracyBinary
from optimizers import Adam
from model import Model
from utilities import train_val_test_split


X, y = spiral_data(samples=100000, classes=2)

y = y.reshape(-1, 1)

X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y, 0.7, 0.15)

'''
dense1 = DenseLayer(n_neurons=16, n_inputs=X.shape[1])
activation1 = LeakyReLU()
dense2 = DenseLayer(n_neurons=16, n_inputs=16)
activation2 = LeakyReLU()
dense3 = DenseLayer(n_neurons=16, n_inputs=16)
activation3 = SigmoidActivation()
loss_function = BinaryCrossEntropy()
optimizer = Adam(learning_rate=0.1, eps=1e-7)
accuracy = AccuracyBinary()
epochs = 1001

for epoch in range(epochs):
    dense1.forward(X)
    activation1.forward(dense1.output)
    dense2.forward(activation1.output)
    activation2.forward(dense2.output)
    dense3.forward(activation2.output)
    activation3.forward(dense3.output)
    loss = loss_function.forward(y, activation3.output)

    loss_function.backward(y, activation3.output)
    activation3.backward(loss_function.dinput)
    dense3.backward(activation3.dinput)
    activation2.backward(dense3.dinput)
    dense2.backward(activation2.dinput)
    activation1.backward(dense2.dinput)
    dense1.backward(activation1.dinput)

    optimizer.update(dense1)
    optimizer.update(dense2)
    optimizer.update(dense3)

    if epoch % 10 == 0:
        print(f'epoch: {epoch}, accuracy: {accuracy.calculate(y, activation3.output):.3f}, loss: {loss}')
'''

epochs = 1501
model = Model(batch_size=1024, epochs=epochs)
model.add_layer(32, X.shape[1], LeakyReLU)
model.add_layer(32, 32, LeakyReLU)
model.add_layer(32, 32, SigmoidActivation)
model.compile(
    optimizer=Adam,
    loss=BinaryCrossEntropy,
    metrics=AccuracyBinary,
)

# Training

model.fit(X_train, y_train, X_val, y_val, verbose=True)
#'''

# Testing

y_pred = model.predict(X_test)
print(f"prediction: {y_pred[5]}, accuracy: {model.config['metrics'].calculate(y_test, y_pred)}")

