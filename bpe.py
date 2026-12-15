# -*- coding: utf-8 -*-
"""手写 BPE（Byte Pair Encoding）分词器。

BPE 是 GPT 系模型（GPT-2/3、LLaMA）分词的底层算法。
它回答：GPT 为什么不按「词」也不按「字」切，而是按「子词」切。

核心流程（大白话）：
  1. 一开始每个字符是一个 token
  2. 反复统计「哪两个相邻 token 最常一起出现」
  3. 把最常黏在一起的那一对合并成一个新 token
  4. 重复，直到词表够大

跑法：python bpe.py
"""


def init_vocab(corpus):
    """把语料里的每个词拆成「字符 + 词尾标记 </w>」，并统计词频。"""
    vocab = {}
    for word in corpus.split():
        chars = " ".join(list(word) + ["</w>"])
        vocab[chars] = vocab.get(chars, 0) + 1
    return vocab


def get_stats(vocab):
    """统计所有相邻 token 对的出现次数（带词频加权）。"""
    pairs = {}
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            pairs[pair] = pairs.get(pair, 0) + freq
    return pairs


def merge_vocab(pair, vocab):
    """把某个相邻对在整个词表里合并掉。"""
    bigram = " ".join(pair)
    replacement = "".join(pair)
    new_vocab = {}
    for word, freq in vocab.items():
        new_vocab[word.replace(bigram, replacement)] = freq
    return new_vocab


def learn_merges(corpus, num_merges):
    """训练：返回 (合并规则列表, 最终词表)。"""
    vocab = init_vocab(corpus)
    merges = []
    for _ in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)   # 频率最高的一对
        vocab = merge_vocab(best, vocab)
        merges.append(best)
    return merges, vocab


def encode(word, merges):
    """把一个词按学到的合并顺序切成 token 列表。"""
    symbols = list(word) + ["</w>"]
    for pair in merges:
        i = 0
        while i < len(symbols) - 1:
            if (symbols[i], symbols[i + 1]) == pair:
                symbols[i : i + 2] = [pair[0] + pair[1]]
            else:
                i += 1
    return symbols


def decode(tokens):
    """把 token 列表拼回字符串。"""
    return "".join(tokens).replace("</w>", " ")


if __name__ == "__main__":
    # BPE 论文（Sennrich 2016）的经典演示语料
    corpus = (
        "low low low low low lower lower "
        "newest newest newest newest newest newest "
        "widest widest widest"
    )

    print("原始语料：", corpus)
    print("=" * 60)

    merges, vocab = learn_merges(corpus, num_merges=10)

    print("训练过程中学到的合并（按顺序）：")
    for i, (a, b) in enumerate(merges, 1):
        print(f"  {i:2d}. {a} + {b}  ->  {a}{b}")

    print("\n最终词表（token 及频次）：")
    for word, freq in sorted(vocab.items()):
        print(f"  {word!r}: {freq}")

    print("\n" + "=" * 60)
    print("用学到的 BPE 切分「没见过」的新词：")
    for w in ["lowest", "newer", "widest", "lower"]:
        print(f"  {w}  ->  {encode(w, merges)}")
