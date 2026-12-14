import os
import math
import time
import inspect
from dataclasses import dataclass
from contextlib import nullcontext

import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

# -----------------------------------------------------------------------------
# 1. 模型结构（精简自 karpathy/build-nanogpt）
# -----------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # 一次性为所有头计算 Q, K, V 投影
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # 输出投影
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()  # (Batch, Time, n_embd)
        qkv = self.c_attn(x)  # (B, T, 3 * C)
        q, k, v = qkv.split(self.n_embd, dim=2)  # 各为 (B, T, C)
        hs = C // self.n_head
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        # PyTorch 内置 FlashAttention（带因果下三角掩码）
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # 合并多头 -> (B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 256    # 上下文长度（原 GPT-2 为 1024）
    vocab_size: int = 50257  # GPT-2 BPE 词表大小（实例化时可对齐到 50304）
    n_layer: int = 4         # Transformer 层数（可按显存调成 6 或 12）
    n_head: int = 4          # 注意力头数（可按显存调成 6 或 12）
    n_embd: int = 256        # 隐藏维度，需整除 n_head（如 256/384/768）


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 输入 Embedding 与输出 lm_head 权重共享
        self.transformer.wte.weight = self.lm_head.weight

        # 参数初始化
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()  # idx: (B, T)
        assert T <= self.config.block_size, f"序列长度 {T} 超过 block_size {self.config.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)  # (T,)
        pos_emb = self.transformer.wpe(pos)  # (T, n_embd)
        tok_emb = self.transformer.wte(idx)  # (B, T, n_embd)
        x = tok_emb + pos_emb                # (B, T, n_embd)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)             # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        # 2D 及以上权重做 weight decay，1D 参数（bias / LayerNorm）不做
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"decay params: {num_decay:,} | no-decay params: {num_nodecay:,}")
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        print(f"using fused AdamW: {use_fused}")
        return torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )


# -----------------------------------------------------------------------------
# 2. 轻量单机 DataLoader（读取 attachments/input.txt）
# -----------------------------------------------------------------------------

class DataLoaderLite:

    def __init__(self, tokens, B, T):
        self.tokens = tokens
        self.B = B
        self.T = T
        assert len(self.tokens) >= B * T + 1, (
            f"数据 token 数 ({len(self.tokens)}) 小于单个 batch ({B * T + 1})，请调小 B 或 T"
        )
        self.reset()

    def reset(self):
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buf[:-1].view(B, T)  # 输入 (B, T)
        y = buf[1:].view(B, T)   # 目标 (B, T)，右移 1 位
        self.current_position += B * T
        if self.current_position + B * T + 1 > len(self.tokens):
            self.current_position = 0
        return x, y


# -----------------------------------------------------------------------------
# 3. 训练配置与主循环（单卡 / CPU 通用）
# -----------------------------------------------------------------------------

base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "attachments", "input.txt")
log_dir = os.path.join(base_dir, "log")

# 设备自动检测
device = "cuda" if torch.cuda.is_available() else "cpu"
device_type = "cuda" if device.startswith("cuda") else "cpu"
use_bf16 = (device_type == "cuda") and torch.cuda.is_bf16_supported()
ctx = torch.autocast(device_type=device_type, dtype=torch.bfloat16) if use_bf16 else nullcontext()
print(f"using device: {device} | bfloat16: {use_bf16}")

# 固定随机种子，保证对照实验可复现
seed = 1337
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.set_float32_matmul_precision("high")

# 读取并切分数据（90% 训练 / 10% 验证）
if not os.path.exists(data_path):
    raise FileNotFoundError(f"找不到数据文件: {data_path}，请将 input.txt 放入仓库根目录的 attachments 文件夹。")

with open(data_path, "r", encoding="utf-8") as f:
    text = f.read()

enc = tiktoken.get_encoding("gpt2")
all_tokens = torch.tensor(enc.encode(text), dtype=torch.long)
split_idx = int(0.9 * len(all_tokens))
train_tokens = all_tokens[:split_idx]
val_tokens = all_tokens[split_idx:]
print(f"total tokens: {len(all_tokens):,} | train: {len(train_tokens):,} | val: {len(val_tokens):,}")

# 超参数（按单卡小实验设置，可自由修改做对照）
B = 16
T = 256
max_steps = 1000
warmup_steps = 100
max_lr = 6e-4
min_lr = max_lr * 0.1
eval_interval = 100
save_interval = 500
prompt = "First Citizen:"

train_loader = DataLoaderLite(train_tokens, B=B, T=T)
val_loader = DataLoaderLite(val_tokens, B=B, T=T)
val_loss_steps = min(20, max(1, (len(val_tokens) - 1) // (B * T)))

# 初始化模型（vocab_size=50304 为 128 的倍数，利于 GPU 对齐）
config = GPTConfig(block_size=T, vocab_size=50304, n_layer=4, n_head=4, n_embd=256)
model = GPT(config).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"model parameters: {total_params:,} ({total_params / 1e6:.2f}M)")


def get_lr(it):
    # 1) 线性预热
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # 2) 超过最大步数保持最小学习率
    if it >= max_steps:
        return min_lr
    # 3) 余弦退火衰减
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=max_lr, device_type=device_type)

os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
with open(log_file, "w", encoding="utf-8") as f:
    pass

for step in range(max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)

    # 定期评估验证集 Loss & 保存 Checkpoint
    if step % eval_interval == 0 or last_step:
        model.eval()
        val_loader.reset()
        val_loss_accum = 0.0
        with torch.no_grad():
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with ctx:
                    _, loss = model(x, y)
                val_loss_accum += loss.detach().item() / val_loss_steps
        print(f"step {step:5d} | val loss: {val_loss_accum:.4f}")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{step} val {val_loss_accum:.4f}\n")

        if step > 0 and (step % save_interval == 0 or last_step):
            ckpt_path = os.path.join(log_dir, f"model_{step:05d}.pt")
            torch.save({
                "model": model.state_dict(),
                "config": model.config,
                "step": step,
                "val_loss": val_loss_accum,
            }, ckpt_path)
            print(f"saved checkpoint: {ckpt_path}")

    # 定期采样生成文本
    if (step > 0 and step % eval_interval == 0) or last_step:
        model.eval()
        num_return_sequences = 2
        max_length = 64
        tokens = torch.tensor(enc.encode(prompt), dtype=torch.long)
        xgen = tokens.unsqueeze(0).repeat(num_return_sequences, 1).to(device)
        sample_rng = torch.Generator(device=device).manual_seed(42)
        while xgen.size(1) < max_length:
            with torch.no_grad():
                with ctx:
                    logits, _ = model(xgen[:, -model.config.block_size:])
                # 只在真实 GPT-2 词表范围内采样，避免采到 50257..50303 的 padding id 导致 decode 报错
                logits = logits[:, -1, :enc.n_vocab].float()
                probs = F.softmax(logits, dim=-1)
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                ix = torch.multinomial(topk_probs, 1, generator=sample_rng)
                xcol = torch.gather(topk_indices, -1, ix)
                xgen = torch.cat((xgen, xcol), dim=1)
        for i in range(num_return_sequences):
            print(f"--- sample {i} ---\n{enc.decode(xgen[i].tolist())}")

    # 单步前向、反向与参数更新
    model.train()
    optimizer.zero_grad()
    x, y = train_loader.next_batch()
    x, y = x.to(device), y.to(device)
    with ctx:
        _, loss = model(x, y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step()
    if device_type == "cuda":
        torch.cuda.synchronize()

    dt = time.time() - t0
    tok_per_sec = (B * T) / dt
    if step % 10 == 0 or last_step:
        print(
            f"step {step:5d} | train loss: {loss.item():.4f} | lr: {lr:.4e} | "
            f"norm: {norm:.4f} | dt: {dt * 1000:.1f}ms | tok/s: {tok_per_sec:.0f}"
        )
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"{step} train {loss.item():.4f}\n")
