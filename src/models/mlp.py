if __package__ and "." in __package__:
    from ..data.ndist import Dataset, as_batch
    from ..loss import cross_entropy
    from ..Tensor import Tensor
else:
    from data.ndist import Dataset, as_batch
    from loss import cross_entropy
    from Tensor import Tensor


class MLP:
    def __init__(self, input_size, hidden_size, output_size):
        self.weights_input_hidden = Tensor.xavier_normal(input_size, hidden_size)
        self.weights_hidden_output = Tensor.xavier_normal(hidden_size, output_size)
        self.bias_hidden = Tensor.zeros((1, hidden_size))
        self.bias_output = Tensor.zeros((1, output_size))

    def forward(self, X):
        inputs = as_batch(X)
        self.hidden_input = inputs @ self.weights_input_hidden + self.bias_hidden
        self.hidden_output = self.hidden_input.sigmoid()
        self.final_input = self.hidden_output @ self.weights_hidden_output + self.bias_output
        self.final_output = self.final_input.softmax()
        return self.final_output

    def backward(self, X, y, output, lr):
        if output is not self.final_output:
            raise ValueError("Use the output of the latest forward pass.")
        loss = cross_entropy(self.final_input, as_batch(y))
        loss.backward(reset_grad=True)

        for parameter in (
            self.weights_input_hidden, self.bias_hidden,
            self.weights_hidden_output, self.bias_output,
        ):
            parameter.step(lr)

    def train(self, X, y, epochs, lr, batch_size=126, validation_data=None):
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

    def inference(self, X):
        return self.forward(X).argmax(axis=1)
