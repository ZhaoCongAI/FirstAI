# -*- coding: utf-8 -*-
"""
矩阵版自动微分引擎（把上一课的标量 Value 升级成 numpy 矩阵）。

和标量版唯一的区别：data / grad 从单个数字变成了 numpy 数组，
新增了矩阵乘法 @、softmax、索引、reshape/transpose、归约等运算。
每个运算仍然"自带一小片反向导数"，backward() 时自动拼接。
"""
import numpy as np


def _unbroadcast(grad, shape):
    """广播的反向：把 (out 形状的) 梯度缩回原来的 shape。
    例如 (3,1) 广播成 (3,4) 后，反向要把 4 列梯度相加还原成 (3,1)。"""
    grad = np.asarray(grad)
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):            # 去掉前面多出来的维度
        grad = grad.sum(axis=0)
    axes = [i for i in range(len(shape)) if shape[i] == 1 and grad.shape[i] > 1]
    if axes:
        grad = grad.sum(axis=tuple(axes), keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.array(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    # ---------------- 加减乘除（带广播）----------------
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _b():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)
        out._backward = _b
        return out

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _b():
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)
        out._backward = _b
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    def __pow__(self, n):
        assert isinstance(n, (int, float)), "只支持常数次方"
        out = Tensor(self.data ** n, (self,), f"**{n}")

        def _b():
            self.grad += n * (self.data ** (n - 1)) * out.grad
        out._backward = _b
        return out

    # ---------------- 矩阵乘法 ----------------
    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _b():
            self.grad += out.grad @ other.data.T   # dC/dA = dC @ B^T
            other.grad += self.data.T @ out.grad   # dC/dB = A^T @ dC
        out._backward = _b
        return out

    def __rmatmul__(self, other):
        return Tensor(other) @ self

    # ---------------- 激活函数 ----------------
    def exp(self):
        out = Tensor(np.exp(self.data), (self,), "exp")

        def _b():
            self.grad += out.data * out.grad
        out._backward = _b
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _b():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _b
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0), (self,), "relu")

        def _b():
            self.grad += (self.data > 0) * out.grad
        out._backward = _b
        return out

    # ---------------- 归约 ----------------
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _b():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)         # 补回被压掉的维度
            self.grad += np.broadcast_to(g, self.data.shape)
        out._backward = _b
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        elif isinstance(axis, int):
            n = self.data.shape[axis]
        else:
            n = int(np.prod([self.data.shape[a] for a in axis]))
        return self.sum(axis=axis, keepdims=keepdims) / n

    # ---------------- softmax（原语，手写反向）----------------
    def softmax(self, axis=-1):
        x = self.data - self.data.max(axis=axis, keepdims=True)  # 数值稳定
        e = np.exp(x)
        s = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(s, (self,), "softmax")

        def _b():
            d = (out.grad * s).sum(axis=axis, keepdims=True)
            self.grad += s * (out.grad - d)
        out._backward = _b
        return out

    # ---------------- 索引 / 变形（embedding 查表、多头拆分用）----------------
    def __getitem__(self, idx):
        out = Tensor(self.data[idx], (self,), "getitem")

        def _b():
            g = np.zeros_like(self.data)
            np.add.at(g, idx, out.grad)             # 把梯度散射回原位置
            self.grad += g
        out._backward = _b
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")

        def _b():
            self.grad += out.grad.reshape(self.data.shape)
        out._backward = _b
        return out

    def transpose(self, *axes):
        if len(axes) == 0:                              # 无参 = 反转所有轴
            axes = tuple(range(self.data.ndim - 1, -1, -1))
        out = Tensor(self.data.transpose(*axes), (self,), "transpose")

        def _b():
            self.grad += out.grad.transpose(np.argsort(axes))
        out._backward = _b
        return out

    # ---------------- 反向传播 ----------------
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)

        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op={self._op!r})"


def cross_entropy(logits, targets):
    """交叉熵损失原语。logits: (T, V)，targets: (T,) 整数标签。
    反向：d = softmax(logits) - onehot(targets)，再除以 T。"""
    T = logits.data.shape[0]
    x = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(x)
    probs = e / e.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(T), targets] + 1e-12).mean()
    out = Tensor(loss, (logits,), "cross_entropy")

    def _b():
        d = probs.copy()
        d[np.arange(T), targets] -= 1
        d /= T
        logits.grad += d
    out._backward = _b
    return out


def numerical_grad(f, x, eps=1e-3):
    """数值梯度，用于验证 autograd 反向是否正确。"""
    orig = x.data.copy()
    num = np.zeros_like(orig)
    it = np.nditer(orig, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        x.data = orig.copy()
        x.data[idx] += eps
        plus = float(f().data)
        x.data = orig.copy()
        x.data[idx] -= eps
        minus = float(f().data)
        num[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    x.data = orig
    return num


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("=== Tensor 梯度校验（解析 vs 数值）===")
    rel = lambda g, n: np.linalg.norm(g - n) / (np.linalg.norm(g) + np.linalg.norm(n) + 1e-12)

    # 校验 matmul + softmax 组合（乘随机权重，让梯度非零）
    A = Tensor(rng.normal(0, 0.1, (3, 4)))
    B = Tensor(rng.normal(0, 0.1, (4, 5)))
    W = Tensor(rng.normal(0, 1, (3, 5)))

    def f1():
        return ((A @ B).softmax(axis=1) * W).sum()
    f1().backward()
    print(f"matmul+softmax: 相对误差 = {rel(A.grad, numerical_grad(f1, A)):.2e}")

    # 校验索引（embedding 查表）
    emb = Tensor(rng.normal(0, 0.1, (10, 4)))
    idx = np.array([2, 5, 2, 8])

    def f2():
        return (emb[idx] ** 2).sum()
    f2().backward()
    print(f"索引(embedding): 相对误差 = {rel(emb.grad, numerical_grad(f2, emb)):.2e}")

    # 校验 LayerNorm 组合（乘随机权重让梯度非零）
    x = Tensor(rng.normal(0, 1, (4, 6)))
    w = Tensor(rng.normal(0, 1, (4, 6)))

    def layernorm(v):
        m = v.mean(axis=-1, keepdims=True)
        var = ((v - m) ** 2).mean(axis=-1, keepdims=True)
        return (v - m) / (var + 1e-5) ** 0.5

    def f3():
        return (layernorm(x) * w).sum()
    f3().backward()
    print(f"LayerNorm 组合: 相对误差 = {rel(x.grad, numerical_grad(f3, x)):.2e}")
