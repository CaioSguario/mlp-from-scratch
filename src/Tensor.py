import numpy as np

class Tensor:
    def __init__(self, data, _children=()):
        # input is a numpy array
        self.data = np.array(data, dtype=np.float32)

        # gradient initialized with 0s
        self.grad = np.zeros_like(self.data, dtype=np.float32) 

        # set containing the tensors which originated the current tensor
        self._prev = set(_children) 
        
        # local backprop function initialized as empty
        self._backward = lambda: None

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
            self.grad += out.grad
            other.grad += out.grad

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
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data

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
        # <= 0, becomes 0
        out_data = np.maximum(0, self.data)
        out = Tensor(out_data, (self,))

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
    def backward(self):
        topo = []
        visited = set()
        self.build_topo(visited, self, topo)

        self.grad = np.ones_like(self.data)

        for node in reversed(topo):
            node._backward()