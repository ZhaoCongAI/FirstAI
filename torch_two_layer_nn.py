# -*- coding: utf-8 -*-
"""用 PyTorch 重写手写版 two_layer_nn.py，逐行对照。

手写版每一段，在 PyTorch 里都有对应物，见注释。
"""
import torch
import torch.nn as nn

torch.manual_seed(1337)

# ---------------- 数据：异或（和手写版一模一样） ----------------
n = 200
X = torch.rand(n, 2) * 2 - 1                          # 200 个点
Y = (X[:, 0] * X[:, 1] > 0).float().unsqueeze(1)      # 同号→1，异号→0

# ---------------- 模型：和手写版完全同构 ----------------
# 手写版: W1(2,4) -> sigmoid -> W2(4,1) -> sigmoid
model = nn.Sequential(
    nn.Linear(2, 4),      # 对应手写的 W1 + b1
    nn.Sigmoid(),         # 对应手写的 A1 = sigmoid(Z1)
    nn.Linear(4, 1),      # 对应手写的 W2 + b2
    nn.Sigmoid(),         # 对应手写的 A2 = sigmoid(Z2)
)

loss_fn = nn.BCELoss()            # 二分类交叉熵 = 手写的 binary_cross_entropy
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)   # 梯度下降，lr 和手写版一样

# ---------------- 训练：和手写版的训练循环一一对应 ----------------
for step in range(5000):
    pred = model(X)             # forward（前向传播）
    loss = loss_fn(pred, Y)     # 算损失

    optimizer.zero_grad()       # 清零梯度 = 手写的 p.grad = 0
    loss.backward()             # 反向传播（自动求所有梯度！手写版要 8 行）
    optimizer.step()            # 更新参数 = 手写的 p.data -= lr * p.grad

    if step % 500 == 0:
        print(f"step {step:5d}  loss = {loss.item():.4f}")

# ---------------- 评估准确率 ----------------
acc = ((pred > 0.5).float() == Y).float().mean()
print(f"\n准确率 = {acc.item():.2%}")
