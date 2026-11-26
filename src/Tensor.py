import numpy as np

class Tensor:
    def __init__(self, data, _children=(), *, dtype=np.float32):
        # input is a numpy array
        self.data = np.array(data, dtype=dtype)

        # gradient initialized with 0s
        self.grad = np.zeros_like(self.data, dtype=np.float32) 

        # set containing the tensors which originated the current tensor
        self._prev = set(_children) 
        
        # local backprop function initialized as empty
        self._backward = lambda: None

    def reshape(self, shape):
        out = Tensor(self.data.reshape(shape), (self,), dtype=self.data.dtype)

        def _backward():
            self.grad += out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    @property
    def shape(self):
        return self.data.shape

    def item(self):
        return self.data.item()

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros(shape, dtype=np.float32))

    @classmethod
    def xavier_normal(cls, fan_in, fan_out):
        return cls(np.random.randn(fan_in, fan_out) * np.sqrt(2 / (fan_in + fan_out)))

    @staticmethod
    def _sum_to_shape(grad, shape):
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)
        for axis, size in enumerate(shape):
            if size == 1 and grad.shape[axis] != 1:
                grad = grad.sum(axis=axis, keepdims=True)
        return grad

    def softmax(self):
        shifted = self.data - self.data.max(axis=-1, keepdims=True)
        exps = np.exp(shifted)
        out = Tensor(exps / exps.sum(axis=-1, keepdims=True), (self,))

        def _backward():
            weighted = (out.grad * out.data).sum(axis=-1, keepdims=True)
            self.grad += out.data * (out.grad - weighted)

        out._backward = _backward
        return out

    def log_softmax(self):
        # Compute log probabilities along the last axis
        shifted = self.data - self.data.max(axis=-1, keepdims=True)
        out = Tensor(shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True)), (self,))

        def _backward():
            total_grad = out.grad.sum(axis=-1, keepdims=True)
            self.grad += out.grad - np.exp(out.data) * total_grad

        out._backward = _backward
        return out

    def argmax(self, axis):
        # Preserve integer class indices at the inference boundary.
        indices = np.argmax(self.data, axis=axis)
        return Tensor(indices, dtype=indices.dtype)

    def _extreme(self, value):
        out = Tensor(value, (self,))

        def _backward():
            selected = self.data == value
            self.grad += selected * (out.grad / selected.sum())

        out._backward = _backward
        return out

    def min(self):
        return self._extreme(self.data.min())

    def max(self):
        return self._extreme(self.data.max())

    def equal(self, other):
        return Tensor(self.data == other.data)

    def sum(self, axis=None):
        out = Tensor(self.data.sum(axis=axis), (self,))

        def _backward():
            grad = out.grad if axis is None else np.expand_dims(out.grad, axis)
            self.grad += grad

        out._backward = _backward
        return out

    def mean(self):
        out = Tensor(self.data.mean(), (self,))

        def _backward():
            self.grad += out.grad / self.data.size

        out._backward = _backward
        return out

    def step(self, learning_rate):
        self.data -= learning_rate * self.grad

    # adds current tensor with another one
    def __add__(self, other):
        # ensures other is a tensor
        if not isinstance(other, Tensor):
            other = Tensor(other)
        
        # calculates new tensor
        out_data = self.data + other.data
        out = Tensor(out_data, (self, other))

        # partial derivatives of sum (always 1)
        def _backward():
            self.grad += self._sum_to_shape(out.grad, self.shape)
            other.grad += self._sum_to_shape(out.grad, other.shape)

        out._backward = _backward
        
        return out

    # multiplies current tensor with another one
    def __mul__(self, other):
        # ensures other is a tensor
        if not isinstance(other, Tensor):
            other = Tensor(other)

        # calculates new tensor
        out_data = self.data * other.data
        out = Tensor(out_data, (self, other))

        # partial derivatives of multiplication
        def _backward():
            self.grad += self._sum_to_shape(out.grad * other.data, self.shape)
            other.grad += self._sum_to_shape(out.grad * self.data, other.shape)

        out._backward = _backward

        return out

    # multiplies matrices
    def __matmul__(self, other):
        # ensures other is a tensor
        if not isinstance(other, Tensor):
            other = Tensor(other)

        # calculates new tensor
        out_data = np.matmul(self.data, other.data)
        out = Tensor(out_data, (self, other))

        # partial derivation of matrices multiplication
        def _backward():
            # @ is the matrix multiplication operator
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward

        return out

    # non-linear function
    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,))

        def _backward():
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    # sigmoid function
    def sigmoid(self):
        out_data = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(out_data, (self,))

        def _backward():
            self.grad += out.grad * (out.data * (1 - out.data))

        out._backward = _backward
        return out

    # finds backward topological order
    def build_topo(self, visited, v, topo):
        if v in visited:
            return

        visited.add(v)

        for parent in v._prev:
            self.build_topo(visited, parent, topo)

        topo.append(v)

    # calculates all gradients
    def backward(self, reset_grad=False):
        topo = []
        visited = set()
        self.build_topo(visited, self, topo)

        if reset_grad:
            for node in topo:
                node.grad.fill(0)
        self.grad.fill(1)

        for node in reversed(topo):
            node._backward()
