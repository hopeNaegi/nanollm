# 复核与复现

[实验报告](../README.md) · [Pre-Norm 记录](../runs/pre/) · [Post-Norm 记录](../runs/post/) · [数据表](../tables/) · [图表](../figures/)

## 16 层模型的代码改动

基于 [原始训练脚本](https://github.com/hopeNaegi/nanollm/blob/f8041d415f4a24de6f83af4eb9781459ed504d5f/train_gpt2.py)。两份副本都在第 233 行创建模型时显式传入 `n_layer=16`。打开 [Pre-Norm](pre/train_gpt2.py#L71-L72) 和 [Post-Norm](post/train_gpt2.py#L71-L72) 的第 71、72 行，可以看到两组之间仅有下面两行不同。

```diff
-        x = x + self.attn(self.ln_1(x))
-        x = x + self.mlp(self.ln_2(x))
+        x = self.ln_1(x + self.attn(x))
+        x = self.ln_2(x + self.mlp(x))
```

实际层数由第 233 行传入。两组都保留最终的 `ln_f` 和原脚本的残差投影初始化公式。

## 一批真实数据

[第一个样本](../runs/pre/example.json)以 `First Citizen:` 开头。输入前三个 token 是 `[5962, 22307, 25]`，目标是 `[22307, 25, 198]`。模型读到冒号时，训练目标是换行符。

每批输入和目标的形状均为 `[16, 256]`。嵌入得到 `[16, 256, 256]`，每个 Block 保持形状，最后映射为 `[16, 256, 50304]` 的 logits。交叉熵衡量下一词元预测误差。反向传播计算梯度，裁剪后由 AdamW 更新参数。

## 运行条件

- Windows，RTX 5060 Laptop GPU，Python 3.10.22，PyTorch 2.9.1+cu128，tiktoken 0.14.0，NumPy 2.2.6，Matplotlib 3.10.9。
- Tiny Shakespeare 用 GPT-2 BPE 编码，按顺序分为 304,222 个训练 token 和 33,803 个验证 token。每次验证从头计算 8 个完整批次，共 32,768 个预测位置。
- 训练种子 1337，4 个头，隐藏维度 256。每组更新 1,000 次，共 4,096,000 个训练位置，包含重复读取的文本。每组第 100 步前线性预热，峰值学习率 0.0006，随后余弦衰减。混合精度 BF16，AdamW，梯度裁剪阈值 1。
- Pre 和 Post 用相同初始权重。两组的 token ID 哈希、每一步的批次起点和学习率均经程序校验。
- 训练损失记录在本步更新前，训练行号为 0 到 999。验证按已完成的更新次数编号，原脚本的最后一次验证在第 999 次更新后，记录器补测第 1,000 次更新后的模型。完整数值以 CSV 为准。
- 固定开头 `First Citizen:`、采样种子 42、Top-50，每次生成两段含前缀的 64 token 文本。各组 `samples.jsonl` 中有文本和 token ID。

## 测量与复核

[记录器](record.py)从对应脚本读取初始化、训练更新和采样代码，额外执行评估并写入独立目录。[复核脚本](check_saved.py)逐一载入第 500、999 和 1,000 步权重，检查验证损失与采样 token，并在最终模型逐层做[跳过测试](../tables/bypass.csv)。每次跳过后恢复原层，不更新权重。

每次验证另外固定第一批 4,096 个位置做诊断。对每个 token 计算隐藏向量的 RMS、Block 输入与输出的余弦相似度和相对改变量，再取均值。第 0 行对应嵌入，不计入跨层统计。梯度取该批平均损失对整个 Block 输出张量的 L2 范数，使用 `autograd.grad`，不会写入优化器。训练日志中裁剪前的参数梯度是另一个量。

[权重清单](../tables/checkpoints.csv)包含 SHA-256、字节数、相对于 `results/norm-16/` 的路径和验证损失。[复核记录](../tables/checkpoints_verified.json)列出重新载入权重后的验证损失和采样比对结果。仓库沿用项目对 `.pt` 的忽略规则。原始权重本地保存，重新训练会产生新权重，环境差异可能影响数值。

## 运行

在仓库根目录打开终端，使用已安装[依赖](requirements.txt)的 Python 环境。中文绘图可使用微软雅黑或 Noto Sans CJK SC。

```powershell
cd results/norm-16/code

# 用归档记录检查两组设置，再绘图。无需下载权重。
python compare.py
python plot.py

# 可选，重新训练两组并验证，全部写入新建的 replay 目录。
python replay.py
```

[compare.py](compare.py) 将[指标汇总](../tables/summary.csv)、[逐层诊断汇总](../tables/diagnostics.csv)和[验证损失](../tables/validation.csv)写入 `../tables/`。[plot.py](plot.py) 将对比图写入 `../figures/`。

[replay.py](replay.py) 将新实验写入 `../replay/`，若目录已存在则停止，保护原结果。训练首次使用 GPT-2 编码器时需要本地缓存或网络。单独运行某个 `train_gpt2.py` 可执行原始训练流程，额外诊断则由记录器提供。
