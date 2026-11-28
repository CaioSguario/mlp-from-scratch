import numpy as np

class Tensor:
    def __init__(self, data, _children=(), *, dtype=np.float32, _op="input", _differentiable=True):
        # input is a numpy array
        self.data = np.array(data, dtype=dtype)

        # gradient initialized with 0s
        self.grad = np.zeros_like(self.data, dtype=np.float32) 

        # Keep operand order and repeated operands, e.g. x * x.
        self._inputs = tuple(_children)
        self._op = _op
        self._prev = self._inputs if _differentiable else ()
        
        # local backprop function initialized as empty
        self._backward = lambda: None

    def reshape(self, shape):
        out = Tensor(self.data.reshape(shape), (self,), dtype=self.data.dtype, _op="reshape")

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
        out = Tensor(exps / exps.sum(axis=-1, keepdims=True), (self,), _op="softmax")

        def _backward():
            weighted = (out.grad * out.data).sum(axis=-1, keepdims=True)
            self.grad += out.data * (out.grad - weighted)

        out._backward = _backward
        return out

    def log_softmax(self):
        # Compute log probabilities along the last axis
        shifted = self.data - self.data.max(axis=-1, keepdims=True)
        out = Tensor(shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True)), (self,), _op="log_softmax")

        def _backward():
            total_grad = out.grad.sum(axis=-1, keepdims=True)
            self.grad += out.grad - np.exp(out.data) * total_grad

        out._backward = _backward
        return out

    def argmax(self, axis):
        # Preserve integer class indices at the inference boundary.
        indices = np.argmax(self.data, axis=axis)
        return Tensor(indices, (self,), dtype=indices.dtype, _op=f"argmax[axis={axis}]", _differentiable=False)

    def _extreme(self, value, op):
        out = Tensor(value, (self,), _op=op)

        def _backward():
            selected = self.data == value
            self.grad += selected * (out.grad / selected.sum())

        out._backward = _backward
        return out

    def min(self):
        return self._extreme(self.data.min(), "min")

    def max(self):
        return self._extreme(self.data.max(), "max")

    def equal(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other, dtype=None)
        return Tensor(self.data == other.data, (self, other), _op="equal", _differentiable=False)

    def sum(self, axis=None):
        out = Tensor(self.data.sum(axis=axis), (self,), _op=f"sum[axis={axis}]")

        def _backward():
            grad = out.grad if axis is None else np.expand_dims(out.grad, axis)
            self.grad += grad

        out._backward = _backward
        return out

    def mean(self):
        out = Tensor(self.data.mean(), (self,), _op="mean")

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
        out = Tensor(out_data, (self, other), _op="add")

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
        out = Tensor(out_data, (self, other), _op="mul")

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
        out = Tensor(out_data, (self, other), _op="matmul")

        # partial derivation of matrices multiplication
        def _backward():
            # @ is the matrix multiplication operator
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward

        return out

    # non-linear function
    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), _op="relu")

        def _backward():
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    # sigmoid function
    def sigmoid(self):
        out_data = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(out_data, (self,), _op="sigmoid")

        def _backward():
            self.grad += out.grad * (out.data * (1 - out.data))

        out._backward = _backward
        return out

    def build_topo(self, visited, v, topo, *, include_nondiff=False):
        # Append each reachable tensor after its operands
        stack = [(v, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                parents = node._inputs if include_nondiff else node._prev
                stack.extend((parent, False) for parent in reversed(parents))

    def print_graph(self):
        # Print each tensor once, from the inputs to this result, in operand order
        nodes = []
        self.build_topo(set(), self, nodes, include_nondiff=True)
        ids = {node: f"t{i}" for i, node in enumerate(nodes)}
        for node in nodes:
            operands = ", ".join(ids[parent] for parent in node._inputs)
            print(f"{ids[node]} = {node._op}({operands})  shape={node.shape}")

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
