# -*- coding: utf-8 -*-
"""用 PyTorch 重写手写版 gpt.py，逐块对照。

手写版每一块，在 PyTorch 里都有对应物，见注释。结构完全一致：
  token embedding + 位置编码 -> N 个 Block -> 最终 LayerNorm -> 输出线性
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- 单头注意力（对应手写版 Attention 里的一个头） ----------------
class Head(nn.Module):
    def __init__(self, emb_dim, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(emb_dim, head_size, bias=False)     # 手写 Wk
        self.query = nn.Linear(emb_dim, head_size, bias=False)   # 手写 Wq
        self.value = nn.Linear(emb_dim, head_size, bias=False)   # 手写 Wv
        # 因果 mask（只看当前及之前），注册成 buffer，不参与梯度
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                    # (B, T, head_size)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * C ** -0.5          # 注意力分数，对应 scores = q @ k.T / sqrt(hd)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # 屏蔽未来
        wei = F.softmax(wei, dim=-1)                       # 注意力权重
        return wei @ v                                     # 加权求和


# ---------------- 多头注意力（对应手写版 Attention 整体） ----------------
class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, n_head, block_size):
        super().__init__()
        head_size = emb_dim // n_head
        self.heads = nn.ModuleList([Head(emb_dim, head_size, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(emb_dim, emb_dim)            # 手写 Wo（输出投影）

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # 多个头拼接
        return self.proj(out)


# ---------------- 前馈网络 FFN（对应手写版 FFN） ----------------
class FeedForward(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),   # 先放大 4 倍
            nn.GELU(),                         # 手写版用 tanh 近似的 gelu，这里用精确版
            nn.Linear(4 * emb_dim, emb_dim),   # 再缩回来
        )

    def forward(self, x):
        return self.net(x)


# ---------------- Transformer Block（对应手写版 Block） ----------------
class Block(nn.Module):
    def __init__(self, emb_dim, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(emb_dim)                       # 手写 layernorm 的 gamma/beta
        self.attn = MultiHeadAttention(emb_dim, n_head, block_size)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.ffn = FeedForward(emb_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # 残差 + 注意力
        x = x + self.ffn(self.ln2(x))    # 残差 + FFN
        return x


# ---------------- GPT 整体（对应手写版 GPT） ----------------
class GPT(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_layer, n_head, block_size):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)    # 手写 tok_emb
        self.position_embedding = nn.Embedding(block_size, emb_dim) # 手写 pos_emb
        self.blocks = nn.Sequential(*[Block(emb_dim, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(emb_dim)                           # 手写最终 layernorm
        self.head = nn.Linear(emb_dim, vocab_size)                  # 手写输出 head

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_embedding(idx)                       # (B, T, emb)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T, emb)
        x = tok + pos                                         # 嵌入 + 位置编码
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.head(x)                                   # (B, T, vocab) logits

    def generate(self, idx, max_new_tokens, temperature=0.8):
        """逐 token 预测，对应手写版 generate()"""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]              # 只看最近 block_size 个
            logits = self(idx_cond)                           # (B, T, vocab)
            logits = logits[:, -1, :] / temperature           # 取最后一个位置的预测
            probs = F.softmax(logits, dim=-1)                 # 温度采样
            idx_next = torch.multinomial(probs, num_samples=1)  # 按概率抽一个
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
