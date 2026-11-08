import numpy as np
import utils.math as mt

class MLP:
    def __init__(self, input_size, hidden_size, output_size):
        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * np.sqrt(2 / (input_size + hidden_size))
        self.weights_hidden_output = np.random.randn(hidden_size, output_size) * np.sqrt(2 / (hidden_size + output_size))
        self.bias_hidden = np.zeros((1, hidden_size))
        self.bias_output = np.zeros((1, output_size))

    def forward(self, X):
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = mt.sigmoid(self.hidden_input)
        self.final_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        self.final_output = mt.softmax(self.final_input)
        return self.final_output

    def backward(self, X, y, output, lr):
        # batch size
        n = X.shape[0]

        # Derivada da funcao de perda 1/2(y - output)^2
        output_error = output - y

        # Derivada da funcao de ativacao sigmoid
        hidden_output_error = self.hidden_output * (1 - self.hidden_output) 

        # Calculo dos error da camada oculta
        hidden_error = np.dot(output_error, self.weights_hidden_output.T) * hidden_output_error

        # Atualizacao dos pesos
        self.weights_hidden_output -= (lr * np.dot(self.hidden_output.T, output_error))/n
        self.bias_output -= (lr * np.sum(output_error, axis=0, keepdims=True))/n
        self.weights_input_hidden -= (lr * np.dot(X.T, hidden_error))/n
        self.bias_hidden -= (lr * np.sum(hidden_error, axis=0, keepdims=True))/n


    def train(self, X, y, epochs, lr, batch_size=126):
        n = X.shape[0]

        for epoch in range(epochs):
            indices = np.random.permutation(n)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for start in range(0, n, batch_size):
                end = start + batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                output = self.forward(X)
                self.backward(X, y, output, lr)

            if (epoch + 1) % 10 == 0:
                output = self.forward(X)

                loss = -np.sum(
                    y * np.log(np.clip(output, 1e-12, 1.0))
                ) / n

                accuracy = np.mean(
                    np.argmax(output, axis=1) ==
                    np.argmax(y, axis=1)
                )

                print(
                    f"Epoch {epoch + 1}, "
                    f"Loss: {loss:.4f}, "
                    f"Accuracy: {accuracy:.4f}"
                )   

    def inference(self, X):
        output = self.forward(X)
        return np.argmax(output, axis = 1)
