# -*- coding: utf-8 -*-
"""对比 SGD 和 Adam 在同一个两层网络上的收敛速度。

用相同初始化、相同数据，只换优化器，记录 loss 曲线。
"""
import torch
import torch.nn as nn
import json

torch.manual_seed(1337)

# 数据：异或（和 torch_two_layer_nn.py 一样）
n = 200
X = torch.rand(n, 2) * 2 - 1
Y = (X[:, 0] * X[:, 1] > 0).float().unsqueeze(1)


def make_model():
    return nn.Sequential(
        nn.Linear(2, 4),
        nn.Sigmoid(),
        nn.Linear(4, 1),
        nn.Sigmoid(),
    )


def run(opt_cls, lr, steps=2000, log_every=20):
    """用指定优化器训练，返回 [step, loss] 列表"""
    torch.manual_seed(1337)          # 固定种子，保证两次初始化完全相同
    model = make_model()
    opt = opt_cls(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()
    rec = []
    for s in range(steps):
        pred = model(X)
        loss = loss_fn(pred, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % log_every == 0:
            rec.append([s, round(loss.item(), 5)])
    return rec


sgd = run(torch.optim.SGD, lr=0.5)
adam = run(torch.optim.Adam, lr=0.01)

print("SGD  最终 loss =", sgd[-1][1])
print("Adam 最终 loss =", adam[-1][1])
print("SGD  降到 0.1 用了", next((s for s, l in sgd if l < 0.1), ">2000"), "步")
print("Adam 降到 0.1 用了", next((s for s, l in adam if l < 0.1), ">2000"), "步")

json.dump({"sgd": sgd, "adam": adam}, open("loss_compare.json", "w"), ensure_ascii=False)
print("已保存 loss_compare.json")
