# -*- coding: utf-8 -*-
"""
两层神经网络（1 个隐藏层）手写实现，仅用 numpy，不用任何深度学习框架。
手动推导反向传播梯度，并用数值梯度做校验，确保推导正确。

网络结构: 输入层 -> 隐藏层(sigmoid) -> 输出层(sigmoid)
损失函数: 二分类交叉熵 (Binary Cross Entropy)
"""
import numpy as np

try:
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except ImportError:
    _HAS_PLT = False


# ---------------------------------------------------------------
# 1. 激活函数及其导数
# ---------------------------------------------------------------
def sigmoid(z):
    """sigmoid: 1 / (1 + exp(-z))，逐元素计算"""
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(a):
    """sigmoid 的导数，输入为已计算的激活值 a = sigmoid(z)
    推导: dsigmoid/dz = sigmoid(z)*(1 - sigmoid(z)) = a*(1-a)
    """
    return a * (1.0 - a)


# ---------------------------------------------------------------
# 2. 前向传播
# ---------------------------------------------------------------
def forward(X, W1, b1, W2, b2):
    """前向传播，同时缓存中间变量供反向传播使用
    X:  (m, n_in)   输入
    W1: (n_in, n_h) 隐藏层权重
    b1: (n_h,)      隐藏层偏置
    W2: (n_h, 1)    输出层权重
    b2: (1,)        输出层偏置
    """
    Z1 = X @ W1 + b1          # 隐藏层线性输出 (m, n_h)
    A1 = sigmoid(Z1)          # 隐藏层激活    (m, n_h)
    Z2 = A1 @ W2 + b2         # 输出层线性输出 (m, 1)
    A2 = sigmoid(Z2)          # 输出层激活    (m, 1)
    cache = (Z1, A1, Z2, A2)
    return A2, cache


# ---------------------------------------------------------------
# 3. 损失函数: 二分类交叉熵
# ---------------------------------------------------------------
def binary_cross_entropy(A2, Y):
    """L = -(1/m) * sum[ y*log(A2) + (1-y)*log(1-A2) ]"""
    m = Y.shape[0]
    # 加 epsilon 防止 log(0)
    A2 = np.clip(A2, 1e-12, 1.0 - 1e-12)
    loss = -np.mean(Y * np.log(A2) + (1.0 - Y) * np.log(1.0 - A2))
    return loss


# ---------------------------------------------------------------
# 4. 反向传播 —— 手动推导梯度
# ---------------------------------------------------------------
def backward(X, Y, cache, W2):
    """返回 (dW1, db1, dW2, db2)，平均到每个样本。
    推导过程（链式法则）:
      dL/dZ2 = A2 - Y                      # sigmoid + BCE 组合后的简洁结果
      dL/dW2 = (1/m) * A1^T @ dZ2
      dL/db2 = (1/m) * sum(dZ2)
      dL/dA1 = dZ2 @ W2^T
      dL/dZ1 = dL/dA1 * sigmoid'(Z1)       # = dA1 * A1*(1-A1)
      dL/dW1 = (1/m) * X^T @ dZ1
      dL/db1 = (1/m) * sum(dZ1)
    """
    Z1, A1, Z2, A2 = cache
    m = X.shape[0]

    # --- 输出层 ---
    dZ2 = A2 - Y                       # (m, 1)
    dW2 = (1.0 / m) * (A1.T @ dZ2)     # (n_h, 1)
    db2 = (1.0 / m) * np.sum(dZ2, axis=0, keepdims=True)  # (1, 1)

    # --- 隐藏层 ---
    dA1 = dZ2 @ W2.T                   # (m, n_h)
    dZ1 = dA1 * sigmoid_derivative(A1) # (m, n_h)
    dW1 = (1.0 / m) * (X.T @ dZ1)      # (n_in, n_h)
    db1 = (1.0 / m) * np.sum(dZ1, axis=0, keepdims=True)  # (1, n_h)

    return dW1, db1, dW2, db2


# ---------------------------------------------------------------
# 5. 梯度校验：数值梯度 vs 解析梯度
# ---------------------------------------------------------------
def numerical_gradients(X, Y, W1, b1, W2, b2, eps=1e-5):
    """对每个参数用中心差分逼近梯度，用于验证反向传播推导是否正确"""
    grads = {}
    for name, param in [("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]:
        grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            old = param[idx]

            param[idx] = old + eps
            _, cache_p = forward(X, W1, b1, W2, b2)
            loss_p = binary_cross_entropy(cache_p[3], Y)

            param[idx] = old - eps
            _, cache_m = forward(X, W1, b1, W2, b2)
            loss_m = binary_cross_entropy(cache_m[3], Y)

            param[idx] = old  # 恢复
            grad[idx] = (loss_p - loss_m) / (2 * eps)
            it.iternext()
        grads[name] = grad
    return grads


# ---------------------------------------------------------------
# 6. 生成数据：异或问题（必须要有隐藏层才能拟合）
# ---------------------------------------------------------------
def make_xor(n=200):
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, size=(n, 2))
    Y = (X[:, 0] * X[:, 1] > 0).astype(int).reshape(-1, 1)  # 同号为正类
    return X, Y


# ---------------------------------------------------------------
# 7. 训练（SGD 全量梯度下降）
# ---------------------------------------------------------------
def train(X, Y, n_h=4, lr=0.5, epochs=5000, seed=42):
    rng = np.random.default_rng(seed)
    n_in = X.shape[1]
    # 初始化：小随机数
    W1 = rng.normal(0, 0.1, (n_in, n_h))
    b1 = np.zeros((1, n_h))
    W2 = rng.normal(0, 0.1, (n_h, 1))
    b2 = np.zeros((1, 1))

    losses = []
    for epoch in range(epochs):
        A2, cache = forward(X, W1, b1, W2, b2)
        loss = binary_cross_entropy(A2, Y)
        losses.append(loss)

        dW1, db1, dW2, db2 = backward(X, Y, cache, W2)

        # 梯度下降更新
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return W1, b1, W2, b2, losses


if __name__ == "__main__":
    X, Y = make_xor(200)

    # --- 先用一次前向+反向，做梯度校验 ---
    rng = np.random.default_rng(0)
    W1 = rng.normal(0, 0.1, (2, 4))
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0, 0.1, (4, 1))
    b2 = np.zeros((1, 1))

    _, cache = forward(X, W1, b1, W2, b2)
    dW1, db1, dW2, db2 = backward(X, Y, cache, W2)
    num_grads = numerical_gradients(X, Y, W1, b1, W2, b2)

    print("=== 梯度校验（解析梯度 vs 数值梯度）===")
    for name, analytic in [("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)]:
        numeric = num_grads[name]
        rel_err = np.linalg.norm(analytic - numeric) / (
            np.linalg.norm(analytic) + np.linalg.norm(numeric) + 1e-12
        )
        print(f"{name}: 相对误差 = {rel_err:.2e}")

    # --- 训练 ---
    W1, b1, W2, b2, losses = train(X, Y)
    A2, _ = forward(X, W1, b1, W2, b2)
    pred = (A2 > 0.5).astype(int)
    acc = np.mean(pred == Y)
    print(f"\n训练完成，准确率 = {acc * 100:.2f}%")

    # --- 可视化（可选，未安装 matplotlib 时跳过）---
    if not _HAS_PLT:
        print("\n提示：未安装 matplotlib，跳过绘图。可执行 `pip install matplotlib` 后重试。")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        axes[0].plot(losses)
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Binary Cross Entropy")

        # 决策边界
        xs = np.linspace(-1.2, 1.2, 200)
        ys = np.linspace(-1.2, 1.2, 200)
        XX, YY = np.meshgrid(xs, ys)
        grid = np.c_[XX.ravel(), YY.ravel()]
        ZZ, _ = forward(grid, W1, b1, W2, b2)
        ZZ = ZZ.reshape(XX.shape)
        axes[1].contourf(XX, YY, ZZ, levels=50, cmap="RdBu", alpha=0.7)
        axes[1].scatter(X[Y[:, 0] == 0, 0], X[Y[:, 0] == 0, 1], c="blue", label="class 0")
        axes[1].scatter(X[Y[:, 0] == 1, 0], X[Y[:, 0] == 1, 1], c="red", label="class 1")
        axes[1].set_title("Decision Boundary")
        axes[1].legend()

        plt.tight_layout()
        plt.show()
