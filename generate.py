# -*- coding: utf-8 -*-
"""加载训练好的迷你 GPT，交互式生成莎士比亚风格文本。

用法: python generate.py
前提: 先运行 python train_shakespeare.py 生成 gpt_shakespeare.npz
"""
import numpy as np
from gpt import GPT

# 重建词表（必须和训练时完全一致）
text = open("shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}

# 用和训练时完全相同的结构实例化模型，再加载参数
model = GPT(vocab_size=vocab_size, emb_dim=64, n_layer=3, n_head=4, block_size=64)
model.load("gpt_shakespeare.npz")
print("模型已加载\n")


def generate(start, n_tokens, temperature=0.8):
    """从 start 开始，逐字符预测 n_tokens 个字符"""
    idx = np.array([stoi[c] for c in start])
    for _ in range(n_tokens):
        cond = idx[-model.block_size:]           # 只看最近 block_size 个字符
        logits = model(cond).data[-1]            # 取最后一个位置的预测
        logits = (logits - logits.max()) / temperature
        e = np.exp(logits)
        probs = e / e.sum()                      # 温度采样
        idx = np.append(idx, np.random.choice(vocab_size, p=probs))
    return "".join(itos[i] for i in idx)


print("输入一个开头（如 'ROMEO:'），回车生成；直接回车退出\n")
while True:
    start = input("> ")
    if not start.strip():
        break
    print(generate(start, 300))
    print()
