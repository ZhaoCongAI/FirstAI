# -*- coding: utf-8 -*-
"""下载 tiny-shakespeare 数据集，尝试多个 GitHub 加速镜像。"""
import urllib.request

urls = [
    "https://ghfast.top/https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://gh-proxy.com/https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://ghproxy.net/https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://raw.gitmirror.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://github.moeyy.xyz/https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
]

for url in urls:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        if len(data) > 100000:  # tiny-shakespeare 约 1MB
            with open("shakespeare.txt", "wb") as f:
                f.write(data)
            print(f"成功: {url}  ({len(data)} bytes)")
            break
        print(f"内容太小({len(data)}B)，跳过: {url}")
    except Exception as e:
        print(f"失败: {url}  ->  {e}")
else:
    print("所有镜像均失败")
