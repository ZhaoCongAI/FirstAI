# -*- coding: utf-8 -*-
"""在 tiny-shakespeare 数据集上训练迷你 GPT，并生成文本。

用法: python train_shakespeare.py [训练步数] [batch大小]
默认 2000 步、batch=4。用 numpy autograd，速度不如 GPU，但能真实训练出效果。
"""
import sys
import numpy as np
from gpt import GPT
from tensor import cross_entropy

# ---------------- 加载并编码数据 ----------------
text = open("shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text], dtype=np.int64)
print(f"语料字符数 = {len(text)}，词表大小 = {vocab_size}")

rng = np.random.default_rng(1337)

# ---------------- 模型与超参数 ----------------
block_size = 64
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 4
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
lr = 3e-3

model = GPT(vocab_size=vocab_size, emb_dim=64, n_layer=3, n_head=4, block_size=block_size)
params = model.params()
print(f"模型参数量 = {sum(p.data.size for p in params)}")


# ---------------- 训练 ----------------
for step in range(steps):
    total_loss = 0.0
    for _ in range(batch_size):                 # mini-batch：采样多个 block 平均梯度
        ix = rng.integers(0, len(data) - block_size - 1)
        xb = data[ix: ix + block_size]
        yb = data[ix + 1: ix + block_size + 1]
        logits = model(xb)
        loss = cross_entropy(logits, yb)
        total_loss += loss.data
        loss.backward()                         # 自动求梯度（累加）

    for p in params:                            # 梯度下降 + 清零
        p.data -= lr * p.grad / batch_size
        p.grad = np.zeros_like(p.grad)

    if step % 200 == 0 or step == steps - 1:
        print(f"step {step:5d}  loss = {total_loss / batch_size:.4f}")


# ---------------- 生成 ----------------
def generate(start, n_tokens, temperature=0.8):
    idx = np.array([stoi[c] for c in start])
    for _ in range(n_tokens):
        cond = idx[-block_size:]
        logits = model(cond).data[-1]           # 只看最后一个位置
        logits = (logits - logits.max()) / temperature
        e = np.exp(logits)
        probs = e / e.sum()
        idx = np.append(idx, np.random.choice(vocab_size, p=probs))
    return "".join(itos[i] for i in idx)

print("\n===== 生成示例 =====\n")
print(generate("\n", 400))

# ---------------- 保存模型 ----------------
model.save("gpt_shakespeare.npz")
print("\n模型已保存到 gpt_shakespeare.npz")
