# -*- coding: utf-8 -*-
"""把 LoRA 挂到 torch_gpt 的 GPT 模型上，看参数量怎么变。

演示：冻结 GPT 的全部参数，只给每个线性层注入一条低秩旁路 A、B，
然后对比「全量微调」和「LoRA」各要训练多少参数。

跑法：python lora_gpt.py
"""
import torch
import torch.nn as nn
from torch_gpt import GPT


def inject_lora(model, r=8, alpha=16):
    """冻结全部参数，并给每个 nn.Linear 挂一条低秩旁路。

    用 forward hook 实现，不替换原层，只在它的输出上「并联」BAx。
    这最接近真实 PEFT 库的做法：原模型结构不动，额外注入可训练旁路。
    """
    # 1. 冻结所有参数
    for p in model.parameters():
        p.requires_grad = False

    # 2. 给每个 Linear 附加 A、B
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            in_f = module.in_features
            out_f = module.out_features
            A = nn.Parameter(torch.randn(in_f, r) * 0.01)
            B = nn.Parameter(torch.zeros(r, out_f))
            # 注册成该层自己的参数，这样会进入 model.parameters()
            module.register_parameter("lora_A", A)
            module.register_parameter("lora_B", B)
            scaling = alpha / r

            def hook(module, inp, out, A=A, B=B, scaling=scaling):
                x = inp[0]
                return out + x @ A @ B * scaling

            module.register_forward_hook(hook)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = GPT(vocab_size=65, emb_dim=128, n_layer=2, n_head=4, block_size=32)

    total = sum(p.numel() for p in model.parameters())
    print(f"GPT 总参数量：{total}")

    inject_lora(model, r=8, alpha=16)
    trainable = count_trainable(model)
    frozen = total - trainable

    print(f"全量微调需训练参数：{total}")
    print(f"LoRA 需训练参数：{trainable}")
    print(f"  其中冻结不动：{frozen}")
    print(f"节省比例：{(1 - trainable / total) * 100:.1f}%\n")

    # 前向验证：挂载后模型能正常跑，输出 shape 不变
    x = torch.randint(0, 65, (2, 16))
    out = model(x)
    print(f"输入 shape：{tuple(x.shape)}")
    print(f"输出 shape：{tuple(out.shape)}（应为 (2, 16, 65)）")
    print("\n挂载 LoRA 后模型可正常前向，shape 不变，但只有极小部分参数需要训练。")
