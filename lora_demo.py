# -*- coding: utf-8 -*-
"""手写 LoRA（低秩适配），看懂「微调到底在调什么」。

核心思想：冻结原权重 W，并联两个低秩小矩阵 A、B，只训练 A、B。
前向从 h = Wx 变成 h = Wx + BAx。

本文件演示三件事：
  1. LoRALinear 层（手写低秩旁路）
  2. 一个「预训练模型」微调到新任务的完整过程
  3. 对比 LoRA 与全量微调的参数量

跑法：python lora_demo.py
"""
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """在普通线性层上并联一条低秩旁路。

    - self.linear：原权重，冻结（requires_grad=False）
    - self.A / self.B：可训练的低秩矩阵（d×r 和 r×d）
    - 前向 = Wx + BAx * (alpha / r)
    """

    def __init__(self, in_features, out_features, r=4, alpha=8):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        # 旁路：A 随机小值，B 初始化为 0（保证训练起点 = 原模型）
        self.A = nn.Parameter(torch.randn(in_features, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, out_features))
        self.scaling = alpha / r
        # 冻结原权重
        self.linear.weight.requires_grad = False

    def forward(self, x):
        base = self.linear(x)                       # Wx，冻结主干
        delta = x @ self.A @ self.B * self.scaling  # BAx，低秩旁路
        return base + delta


def count_trainable(model):
    """统计可训练参数个数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def demo():
    d = 64        # 特征维度
    r = 4         # 低秩
    n = 200       # 样本数
    torch.manual_seed(0)

    # ---- 造一个「预训练」好的权重 W0（模型已经会的）----
    W0 = torch.randn(d, d) * 0.1

    # ---- 新任务：目标权重 = W0 + 一个低秩增量 ΔW（秩恰好为 r）----
    # 这正是 LoRA 的假设：微调带来的变化是低秩的
    U = torch.randn(d, r) * 0.3
    V = torch.randn(r, d) * 0.3
    W_target = W0 + U @ V          # ΔW = U @ V，秩为 r

    x = torch.randn(n, d)
    y = x @ W_target.T             # 新任务的目标输出

    # ---- 用 LoRA 微调：载入 W0，冻结它，只训练 A、B ----
    model = LoRALinear(d, d, r=r, alpha=8)
    with torch.no_grad():
        model.linear.weight.copy_(W0)

    print(f"特征维度 d = {d}，低秩 r = {r}")
    print(f"全量微调需训练参数：{d * d}")
    print(f"LoRA 需训练参数：{count_trainable(model)}")
    print(f"节省比例：{(1 - count_trainable(model) / (d * d)) * 100:.1f}%\n")

    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )
    loss_fn = nn.MSELoss()

    print("开始微调（每 400 步打印一次 loss）：")
    for step in range(2000):
        out = model(x)
        loss = loss_fn(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 400 == 0:
            print(f"  step {step:4d}  loss = {loss.item():.6f}")

    with torch.no_grad():
        final_loss = loss_fn(model(x), y).item()
    print(f"\n微调完成，最终 loss = {final_loss:.6f}")
    print("loss 接近 0，说明冻结的 W0 + 低秩旁路 BA 成功逼近了目标权重。")


if __name__ == "__main__":
    demo()
