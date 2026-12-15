# -*- coding: utf-8 -*-
"""
迷你自动微分引擎（参考 Karpathy 的 micrograd）。

核心思想：把每个数字包成一个 Value 对象，记下它是"哪两个数、用什么运算"得到的
（即一张计算图）。当你对最后结果调用 backward() 时，用链式法则从后往前，
自动把梯度反传回每个输入 —— 你完全不用手推导数。

大约 150 行，但已经能做真正的神经网络训练。
"""
import math
import numpy as np


class Value:
    """包装一个标量，并记录它参与的计算图，支持自动求导。"""

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data                      # 数值本身
        self.grad = 0.0                       # 梯度（累积）
        self._backward = lambda: None         # 本节点的反向函数（闭包）
        self._prev = set(_children)           # 它的"父节点"（谁算出了我）
        self._op = _op                        # 运算名，方便调试
        self.label = label

    # ---------- 算术运算：每个都同时定义"前向"和"反向" ----------
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad      # d(x+y)/dx = 1
            other.grad += out.grad     # d(x+y)/dy = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad   # d(x*y)/dx = y
            other.grad += self.data * out.grad   # d(x*y)/dy = x
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "只支持常数次方"
        out = Value(self.data ** other, (self,), f"**{other}")

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad     # d(e^x)/dx = e^x
        out._backward = _backward
        return out

    def log(self):
        x = self.data
        out = Value(math.log(x), (self,), "log")

        def _backward():
            self.grad += (1.0 / x) * out.grad    # d(ln x)/dx = 1/x
        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t ** 2) * out.grad # d(tanh)/dx = 1 - tanh^2
        out._backward = _backward
        return out

    # ---------- 反向传播：拓扑排序 + 从后往前跑 ----------
    def backward(self):
        topo, visited = [], set()

        def build(v):                          # 深度优先，把依赖关系排好序
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)

        self.grad = 1.0                        # 自己对自己的导数是 1
        for v in reversed(topo):               # 从结果倒着往回传
            v._backward()

    # ---------- 便捷运算符 ----------
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other ** -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def __rtruediv__(self, other):
        return other * self ** -1

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


def sigmoid(v):
    """sigmoid 用基础运算组合出来：1 / (1 + e^-x)。
    注意：这里没有手写任何导数，autograd 会自动求出来。"""
    return 1.0 / (1.0 + (-v).exp())


def numerical_grad(f, x, eps=1e-6):
    """数值梯度：暴力验证 autograd 算得对不对。"""
    x.data += eps
    plus = f().data
    x.data -= 2 * eps
    minus = f().data
    x.data += eps
    return (plus - minus) / (2 * eps)


if __name__ == "__main__":
    # ============ 演示 1：随便写个表达式，自动求导 ============
    print("=== 演示 1：任意表达式，自动求导 ===")
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")

    def f():
        # 随便写个复杂式子（每次都重新构建，这样数值校验才准确）
        return (a * b + c).tanh() + a.exp() / (b ** 2)

    d = f()
    d.backward()
    print(f"d = {d.data:.4f}")
    print(f"a.grad = {a.grad:.6f}   数值校验 = {numerical_grad(f, a):.6f}")
    print(f"b.grad = {b.grad:.6f}   数值校验 = {numerical_grad(f, b):.6f}")
    print(f"c.grad = {c.grad:.6f}   数值校验 = {numerical_grad(f, c):.6f}")

    # ============ 演示 2：用它搭两层神经网络，训练 XOR ============
    print("\n=== 演示 2：两层神经网络，训练 XOR ===")
    rng = np.random.default_rng(42)
    n_in, n_h = 2, 4
    # 参数全部用 Value 包装
    W1 = [[Value(rng.normal(0, 0.1)) for _ in range(n_h)] for _ in range(n_in)]
    b1 = [Value(0.0) for _ in range(n_h)]
    W2 = [[Value(rng.normal(0, 0.1))] for _ in range(n_h)]
    b2 = [Value(0.0)]

    params = [w for row in W1 for w in row] + b1 + [w for row in W2 for w in row] + b2

    def forward(x1, x2):
        """前向传播：X -> 隐藏层(tanh) -> 输出(tanh)"""
        a1 = [(x1 * W1[0][j] + x2 * W1[1][j] + b1[j]).tanh() for j in range(n_h)]
        out = sum(a1[j] * W2[j][0] for j in range(n_h)) + b2[0]
        return out.tanh()

    def loss(x1, x2, y):
        """均方误差：(预测 - 目标)^2，全部用 Value 运算自动求导"""
        return (forward(x1, x2) - y) ** 2

    # 生成 XOR 数据（目标用 -1 和 +1 表示两类）
    data = []
    for _ in range(100):
        x1 = rng.uniform(-1, 1)
        x2 = rng.uniform(-1, 1)
        y = 1.0 if (x1 * x2 > 0) else -1.0
        data.append((x1, x2, y))

    # 训练
    lr = 1.0
    for epoch in range(300):
        total_loss = 0.0
        for x1, x2, y in data:
            l = loss(x1, x2, y)
            total_loss += l.data
            l.backward()                     # 自动求所有参数的梯度（累加）
        for p in params:                     # 梯度下降更新 + 清零
            p.data -= lr * p.grad / len(data)
            p.grad = 0.0
        if epoch % 50 == 0:
            print(f"epoch {epoch:3d}  loss = {total_loss / len(data):.4f}")

    # 准确率
    correct = sum(1 for x1, x2, y in data if (forward(x1, x2).data > 0) == (y > 0))
    print(f"\n准确率 = {correct / len(data) * 100:.2f}%")
