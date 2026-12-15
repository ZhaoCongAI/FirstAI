# -*- coding: utf-8 -*-
"""
从零实现的迷你 GPT（字符级语言模型），只用 numpy + 上一课的 Tensor autograd。

结构（对应标准 Transformer）：
  输入 token -> token embedding + 位置编码
      -> N 个 Block（每个 Block：LayerNorm -> 多头注意力 -> 残差；LayerNorm -> FFN -> 残差）
      -> 最终 LayerNorm -> 输出线性 -> logits

你在这里只看到 forward（前向），梯度完全由 Tensor 自动计算。
"""
import numpy as np
from tensor import Tensor, cross_entropy

rng = np.random.default_rng(42)


# ---------------- 激活函数：GELU（用 tanh 近似，纯组合实现）----------------
def gelu(x):
    return 0.5 * x * (1.0 + ((2 / np.pi) ** 0.5 * (x + 0.044715 * x ** 3)).tanh())


# ---------------- LayerNorm（用基础运算组合出来，反向自动）----------------
def layernorm(x, gamma, beta, eps=1e-5):
    m = x.mean(axis=-1, keepdims=True)
    var = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / (var + eps) ** 0.5 * gamma + beta


# ---------------- 线性层 ----------------
class Linear:
    def __init__(self, in_dim, out_dim):
        self.W = Tensor(rng.normal(0, 0.02, (in_dim, out_dim)))
        self.b = Tensor(np.zeros(out_dim, dtype=np.float32))

    def __call__(self, x):
        return x @ self.W + self.b

    def params(self):
        return [self.W, self.b]


# ---------------- 多头注意力 ----------------
class Attention:
    def __init__(self, emb_dim, n_head):
        self.n_head = n_head
        self.hd = emb_dim // n_head                     # 每个头的维度
        # 每个头有自己独立的 Q/K/V 投影和输出投影
        self.Wq = [Linear(emb_dim, self.hd) for _ in range(n_head)]
        self.Wk = [Linear(emb_dim, self.hd) for _ in range(n_head)]
        self.Wv = [Linear(emb_dim, self.hd) for _ in range(n_head)]
        self.Wo = [Linear(self.hd, emb_dim) for _ in range(n_head)]

    def __call__(self, x, mask):
        outs = []
        for h in range(self.n_head):
            q = self.Wq[h](x)                           # (T, hd)
            k = self.Wk[h](x)                           # (T, hd)
            v = self.Wv[h](x)                           # (T, hd)
            scores = q @ k.transpose() / (self.hd ** 0.5)   # (T, T) 注意力分数
            scores = scores + mask                      # 加上因果 mask（屏蔽未来）
            attn = scores.softmax(axis=-1)              # (T, T) 注意力权重
            outs.append(self.Wo[h](attn @ v))           # 加权求和 + 输出投影
        return sum(outs)                                # 多个头相加

    def params(self):
        ps = []
        for h in range(self.n_head):
            ps += self.Wq[h].params() + self.Wk[h].params()
            ps += self.Wv[h].params() + self.Wo[h].params()
        return ps


# ---------------- 前馈网络 FFN ----------------
class FFN:
    def __init__(self, emb_dim):
        self.fc1 = Linear(emb_dim, 4 * emb_dim)         # 先放大 4 倍
        self.fc2 = Linear(4 * emb_dim, emb_dim)         # 再缩回来

    def __call__(self, x):
        return self.fc2(gelu(self.fc1(x)))

    def params(self):
        return self.fc1.params() + self.fc2.params()


# ---------------- Transformer Block（残差 + 注意力 + FFN）----------------
class Block:
    def __init__(self, emb_dim, n_head):
        self.attn = Attention(emb_dim, n_head)
        self.ffn = FFN(emb_dim)
        self.ln1_g = Tensor(np.ones(emb_dim, dtype=np.float32))
        self.ln1_b = Tensor(np.zeros(emb_dim, dtype=np.float32))
        self.ln2_g = Tensor(np.ones(emb_dim, dtype=np.float32))
        self.ln2_b = Tensor(np.zeros(emb_dim, dtype=np.float32))

    def __call__(self, x, mask):
        # 残差连接：x + 注意力(LayerNorm(x))
        x = x + self.attn(layernorm(x, self.ln1_g, self.ln1_b), mask)
        # 残差连接：x + FFN(LayerNorm(x))
        x = x + self.ffn(layernorm(x, self.ln2_g, self.ln2_b))
        return x

    def params(self):
        return (self.attn.params() + self.ffn.params()
                + [self.ln1_g, self.ln1_b, self.ln2_g, self.ln2_b])


# ---------------- GPT 整体 ----------------
class GPT:
    def __init__(self, vocab_size, emb_dim, n_layer, n_head, block_size):
        self.block_size = block_size
        self.tok_emb = Tensor(rng.normal(0, 0.02, (vocab_size, emb_dim)))   # 词嵌入表
        self.pos_emb = Tensor(rng.normal(0, 0.02, (block_size, emb_dim)))   # 位置编码
        self.blocks = [Block(emb_dim, n_head) for _ in range(n_layer)]
        self.ln_f_g = Tensor(np.ones(emb_dim, dtype=np.float32))
        self.ln_f_b = Tensor(np.zeros(emb_dim, dtype=np.float32))
        self.head = Linear(emb_dim, vocab_size)                             # 输出投影

    def __call__(self, idx):
        T = idx.shape[0]
        x = self.tok_emb[idx] + self.pos_emb[np.arange(T)]   # 嵌入 + 位置编码
        # 因果 mask：只允许看到当前位置及之前
        mask = np.tril(np.ones((T, T), dtype=np.float32))
        mask = (1.0 - mask) * -1e9
        for block in self.blocks:
            x = block(x, mask)
        x = layernorm(x, self.ln_f_g, self.ln_f_b)
        return self.head(x)                                  # (T, vocab) logits

    def params(self):
        ps = [self.tok_emb, self.pos_emb, self.ln_f_g, self.ln_f_b] + self.head.params()
        for b in self.blocks:
            ps += b.params()
        return ps

    def save(self, path):
        """按参数顺序保存成 numpy 文件（.npz）"""
        d = {}
        for i, p in enumerate(self.params()):
            d[f"p{i}"] = p.data
        np.savez(path, **d)

    def load(self, path):
        """按相同顺序从 numpy 文件加载参数"""
        d = np.load(path)
        for i, p in enumerate(self.params()):
            p.data = d[f"p{i}"]


# ---------------- 训练与生成 ----------------
if __name__ == "__main__":
    # 内置语料（字符级）
    text = ("transformers learn to predict the next character one at a time. "
            "attention lets each position look back at the whole sequence. "
            "the model is a tiny gpt built from scratch with numpy. ") * 8

    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text])

    model = GPT(vocab_size=vocab_size, emb_dim=32, n_layer=2, n_head=2, block_size=32)
    params = model.params()
    print(f"词表大小 = {vocab_size}，参数量 = {sum(p.data.size for p in params)}")

    # 训练
    lr = 3e-3
    for step in range(600):
        ix = rng.integers(0, len(data) - model.block_size - 1)
        xb = data[ix: ix + model.block_size]
        yb = data[ix + 1: ix + model.block_size + 1]

        logits = model(xb)                 # (T, vocab)
        loss = cross_entropy(logits, yb)   # 预测下一个字符
        loss.backward()                    # 自动求所有参数梯度

        for p in params:                   # 梯度下降更新 + 清零
            p.data -= lr * p.grad
            p.grad = np.zeros_like(p.grad)

        if step % 100 == 0:
            print(f"step {step:3d}  loss = {loss.data:.4f}")

    # 生成
    def softmax_np(x):
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    def generate(start, n_tokens):
        idx = np.array([stoi[c] for c in start])
        for _ in range(n_tokens):
            cond = idx[-model.block_size:]
            logits = model(cond)
            probs = softmax_np(logits.data[-1])
            idx = np.append(idx, np.random.choice(vocab_size, p=probs))
        return "".join(itos[i] for i in idx)

    print("\n=== 生成示例（温度采样）===")
    print(generate("the ", 120))
