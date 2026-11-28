from numbers import Integral

import numpy as np

from data.ndist import Dataset, as_batch
from losses import cross_entropy
from arch.Tensor import Tensor


class MLP:
    def __init__(self, input_size, hidden_sizes=None, output_size=None, *, hidden_size=None):
        if hidden_sizes is None:
            hidden_sizes = hidden_size
        elif hidden_size is not None:
            raise TypeError("Specify only one of hidden_sizes and hidden_size.")

        if isinstance(hidden_sizes, Integral):
            hidden_sizes = [hidden_sizes]
        elif not isinstance(hidden_sizes, (list, tuple)):
            raise TypeError("hidden_sizes must be an integer or a list or tuple of widths.")

        sizes = [input_size, *hidden_sizes, output_size]
        if any(isinstance(size, bool) or not isinstance(size, Integral) or size <= 0 for size in sizes):
            raise ValueError("All layer sizes must be positive integers.")

        self.layers = []
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            weight = Tensor.xavier_normal(fan_in, fan_out)
            bias = Tensor.zeros((1, fan_out))
            self.layers.append((weight, bias))

    def forward(self, X):
        activation = as_batch(X)
        for weight, bias in self.layers[:-1]:
            activation = (activation @ weight + bias).sigmoid()

        weight, bias = self.layers[-1]
        self.final_input = activation @ weight + bias
        self.final_output = self.final_input.softmax()
        return self.final_output

    def backward(self, X, y, output, lr):
        if output is not self.final_output:
            raise ValueError("Use the output of the latest forward pass.")
        loss = cross_entropy(self.final_input, as_batch(y))
        #loss.print_graph()
        loss.backward(reset_grad=True)

        for weight, bias in self.layers:
            weight.step(lr)
            bias.step(lr)


    def print_weights(self):
        # Print the full weight matrix for each layer, in forward order
        for index, (weight, _) in enumerate(self.layers, start=1):
            print(f"Layer {index} weights {weight.shape}:")
            print(np.array2string(weight.data, threshold=weight.data.size, floatmode="unique"))

    def train(self, X, y, epochs, lr, batch_size=126, validation_data=None, *, print_weights=False):
        X, y = as_batch(X), as_batch(y)
        dataset = Dataset(X, y)
        for epoch in range(epochs):
            for X_batch, y_batch in dataset.batches(batch_size):
                output = self.forward(X_batch)
                self.backward(X_batch, y_batch, output, lr)

            if (epoch + 1) % 10 == 0:
                eval_X, eval_y = (X, y) if validation_data is None else validation_data
                prefix = "" if validation_data is None else "Validation "
                output = self.forward(eval_X)
                loss = cross_entropy(self.final_input, eval_y)
                accuracy = output.argmax(axis=1).equal(eval_y.argmax(axis=1)).mean()
                print(
                    f"Epoch {epoch + 1}, "
                    f"{prefix}Loss: {loss.item():.4f}, "
                    f"{prefix}Accuracy: {accuracy.item():.4f}"
                )

            if print_weights:
                print(f"Epoch {epoch + 1} weights:")
                self.print_weights()

    def inference(self, X):
        return self.forward(X).argmax(axis=1)
