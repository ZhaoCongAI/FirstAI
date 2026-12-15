# -*- coding: utf-8 -*-
"""用 PyTorch 训练莎士比亚 GPT，对比 numpy 版 train_shakespeare.py。

用法: python torch_train_shakespeare.py [训练步数]
"""
import sys
import torch
import torch.nn.functional as F
from torch_gpt import GPT

torch.manual_seed(1337)

# ---------------- 数据（和 numpy 版完全一样） ----------------
text = open("shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"语料字符数 = {len(text)}，词表大小 = {vocab_size}")

# ---------------- 超参数（和 numpy 版一致，但 batch 更大） ----------------
block_size = 64
batch_size = 32          # numpy 版是 4，PyTorch 向量化可以开大
emb_dim = 64
n_layer = 3
n_head = 4
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
lr = 1e-3

model = GPT(vocab_size, emb_dim, n_layer, n_head, block_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)   # AdamW 比 SGD 收敛更快
print(f"模型参数量 = {sum(p.numel() for p in model.parameters())}")


def get_batch():
    """随机采样 batch_size 个片段，对应 numpy 版的 mini-batch"""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


# ---------------- 训练 ----------------
for step in range(steps):
    xb, yb = get_batch()
    logits = model(xb)                                        # forward
    loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))  # 预测下一个字符

    optimizer.zero_grad()
    loss.backward()                                           # 自动求梯度
    optimizer.step()

    if step % 200 == 0 or step == steps - 1:
        print(f"step {step:5d}  loss = {loss.item():.4f}")


# ---------------- 生成 ----------------
@torch.no_grad()
def generate(start, n_tokens, temperature=0.8):
    idx = torch.tensor([[stoi[c] for c in start]], dtype=torch.long)
    out = model.generate(idx, n_tokens, temperature)
    return "".join(itos[i] for i in out[0].tolist())


print("\n===== 生成示例 =====\n")
print(generate("\n", 400))
