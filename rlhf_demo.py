# -*- coding: utf-8 -*-
"""最小 RLHF 演示：看清「奖励」和「别跑偏(KL)」的拔河。

把 PPO 的核心权衡浓缩成一个最简模型：
  J(μ) = E[奖励] − β · KL(策略 ‖ 原模型)

场景：生成模型输出一个标量 y（可以理解为「回答的某种属性」）。
奖励模型 R(y) 模拟人类偏好，但它「有缺陷」——
人类真正喜欢 y≈1，可它误把 y=5 判成了更高的奖励（假峰）。

跑法：python rlhf_demo.py
"""
import numpy as np


def reward(y):
    """奖励模型：真峰在 y=1，但误给 y=5 一个更高的假峰。"""
    return 5.0 * np.exp(-((y - 5.0) ** 2)) + 2.0 * np.exp(-((y - 1.0) ** 2))


def objective(mu, beta, mu_ref, sigma):
    """PPO 目标 = 期望奖励 − β·KL。高斯策略下 KL 有闭式解。"""
    # 数值积分估计 E[R(y)]（y 服从 N(mu, sigma)）
    ys = np.linspace(-3, 8, 2000)
    pdf = np.exp(-((ys - mu) ** 2) / (2 * sigma ** 2))
    pdf /= pdf.sum()
    expected_reward = float((reward(ys) * pdf).sum())

    kl = (mu - mu_ref) ** 2 / (2 * sigma ** 2)   # 高斯 KL 的闭式解
    return expected_reward - beta * kl


if __name__ == "__main__":
    sigma = 0.5
    mu_ref = 0.0       # 预训练模型（原模型）的初始位置

    print("奖励模型 R(y)：人类真喜欢 y≈1，但它误把 y=5 判成更高分\n")
    print("扫描不同 β（KL 权重），看策略的最优 μ 落在哪：\n")

    mus = np.linspace(-3, 8, 2000)
    for beta in [0.0, 0.3, 1.0, 5.0]:
        vals = [objective(mu, beta, mu_ref, sigma) for mu in mus]
        best_mu = mus[int(np.argmax(vals))]
        print(f"  β = {beta:<4}  最优 μ = {best_mu:+.2f}   "
              f"（相对原模型偏移 {best_mu - mu_ref:+.2f}）")

    print("\n结论：")
    print("  β=0   （只看奖励）：μ 被假峰骗到 y≈5，疯狂刷分，人类其实不喜欢。")
    print("  β 越大（KL 越强） ：μ 被保险绳拉住，只小步挪动，不会被假奖励带偏。")
