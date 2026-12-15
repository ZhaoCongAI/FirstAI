# -*- coding: utf-8 -*-
"""最小可跑的 RAG 原型。

RAG = Retrieval-Augmented Generation（检索增强生成），一句话概括：
  把知识库切块 -> 变成向量存起来 -> 提问时找出最相关的几块 -> 拼进答案。

本文件用最朴素的手写方式走通全流程（不依赖任何外部模型 / API）：
  1. 读文档、按段落切块
  2. 字符 n-gram 词袋 + TF-IDF 向量化
  3. 余弦相似度检索 top-k
  4. 模板拼接生成答案

跑法：python rag_demo.py
之后要升级，只需替换「向量化」和「生成」两步，其余结构不变。
"""
import re
import os
import json
import urllib.request
import numpy as np


# ---------- 第 1 步：读文档、切块 ----------
def load_chunks(path):
    """按空行把文档切成一块一块，丢弃过短的块（如残留空行、纯标题）。"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    chunks = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if len(block) >= 8:
            chunks.append(block)
    return chunks


# ---------- 第 2 步：向量化 ----------
def extract_grams(text):
    """把一段中文拆成单字 + 相邻两字的组合（unigram + bigram）。

    中文没有空格分词，字符 n-gram 是最简单、无需词典的切法。
    例如「报销制度」拆出：报、销、制、度、报销、销制、制度——
    这样提问「怎么报销」和文档「报销制度」能撞上共同 bigram「报销」。
    """
    text = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", text)  # 只留中文/字母/数字
    grams = list(text)                       # unigram：每个字
    for i in range(len(text) - 1):           # bigram：相邻两字
        grams.append(text[i:i + 2])
    return grams


def build_vocab(chunks):
    """扫描所有块，把出现过的 n-gram 编上号，作为向量维度。"""
    vocab = {}
    for c in chunks:
        for g in extract_grams(c):
            if g not in vocab:
                vocab[g] = len(vocab)
    return vocab


def vectorize(text, vocab):
    """把一段文字变成一个词频向量：每个维度 = 对应 n-gram 出现次数。"""
    vec = np.zeros(len(vocab), dtype=np.float32)
    for g in extract_grams(text):
        if g in vocab:
            vec[vocab[g]] += 1
    return vec


def compute_idf(chunks, vocab):
    """计算每个 n-gram 的 IDF（逆文档频率）。

    核心思想：出现越普遍的词（如「公司」「员工」）区分度越低，权重应越小；
    只有少数块才有的词（如「报销」「年假」）才是关键线索。这就是 TF-IDF 的 IDF。
    """
    n = len(chunks)
    df = np.zeros(len(vocab), dtype=np.float32)
    for c in chunks:
        seen = set(extract_grams(c))       # 一个块里重复出现，只算一次文档频率
        for g in seen:
            if g in vocab:
                df[vocab[g]] += 1
    idf = np.log((n + 1) / (df + 1)) + 1   # +1 平滑，避免除零
    return idf


# ---------- 第 3 步：检索 ----------
def cosine(a, b):
    """余弦相似度：两向量夹角越小（越指向同一方向）值越接近 1。"""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if denom == 0 else float(np.dot(a, b) / denom)


def search(query, chunks, chunk_vecs, vocab, idf, top_k=3):
    """把问题也向量化，和每一块的向量算余弦相似度，取最相近的 top_k 块。"""
    q = vectorize(query, vocab) * idf
    scores = [cosine(q, chunk_vecs[i]) for i in range(len(chunks))]
    order = np.argsort(scores)[::-1][:top_k]
    return [(i, scores[i]) for i in order]


# ---------- 第 4 步：生成 ----------
def build_answer(query, hits, chunks):
    """把检索到的段落原文 + 相似度拼成答案，作为无大模型时的兜底。"""
    lines = [f"问：{query}", "", "回答（基于检索到的规章条文）：", ""]
    for idx, score in hits:
        lines.append(f"〔相似度 {score:.2f}〕 {chunks[idx]}")
        lines.append("")
    lines.append("注：当前为原文拼接（未调用大模型，设置 DEEPSEEK_API_KEY 后可升级）。")
    return "\n".join(lines)


def generate_with_llm(query, hits, chunks):
    """把检索到的条文喂给 DeepSeek，生成自然答案（RAG 的 G 升级版）。

    这是「检索增强」的关键：不是让大模型凭空答，而是把最相关的段落
    作为 context 塞进 prompt，并要求它只依据这些条文回答、不要编造。
    """
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return None

    context = "\n\n".join(
        f"【条文 {i + 1}】{chunks[idx]}" for i, (idx, _) in enumerate(hits)
    )
    system = "你是严谨的公司规章制度问答助手，只依据用户提供的规章条文回答，不要编造条文里没有的内容。"
    user = f"请仅根据以下规章条文回答用户问题，用简洁的中文。\n\n【规章条文】\n{context}\n\n【用户问题】\n{query}"

    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.3,
        "stream": False,
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def answer(query, hits, chunks):
    """先试大模型生成，没配 key 或出错则回退到原文拼接。"""
    try:
        text = generate_with_llm(query, hits, chunks)
        if text:
            refs = "\n".join(f"  · {chunks[idx]}" for idx, _ in hits)
            return f"问：{query}\n\n回答：{text}\n\n（检索依据）\n{refs}"
    except Exception as e:
        print(f"[提示] 大模型调用失败，回退到原文拼接：{e}")
    return build_answer(query, hits, chunks)


if __name__ == "__main__":
    chunks = load_chunks("company_policy.txt")
    vocab = build_vocab(chunks)
    idf = compute_idf(chunks, vocab)
    # 每块向量都乘上 IDF 权重，一次性算好备用
    chunk_vecs = [vectorize(c, vocab) * idf for c in chunks]

    print(f"文档切成了 {len(chunks)} 块，向量维度 {len(vocab)}")

    demo_queries = [
        "报销需要什么材料？",
        "请年假能休几天？",
        "迟到会有什么后果？",
        "出差住宿标准是多少？",
    ]
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        print("已检测到 DEEPSEEK_API_KEY，将调用大模型生成自然回答。\n")
    else:
        print("未检测到 DEEPSEEK_API_KEY，先用原文拼接演示；设置后即可接大模型。\n")

    for q in demo_queries:
        hits = search(q, chunks, chunk_vecs, vocab, idf)
        print("=" * 60)
        print(answer(q, hits, chunks))

    print("=" * 60)
    print("可以继续输入问题试试（输入 exit 退出）：")
    while True:
        q = input("\n>>> ").strip()
        if q.lower() in ("exit", "quit", "q"):
            break
        if not q:
            continue
        hits = search(q, chunks, chunk_vecs, vocab, idf)
        print(answer(q, hits, chunks))
