# 技术报告：从零构建 16.10M 小型自回归语言模型与架构对照实验

> **项目仓库**：`https://github.com/hopeNaegi/nanollm`  
> **硬件环境**：单卡 `NVIDIA GeForce RTX 5060 Laptop GPU`（PyTorch `2.9.1+cu128` + `bfloat16`）  
> **报告范围**：覆盖阶段 `01`（现代 LLM 全貌认知）、阶段 `02`（从零搭建并训练基线模型与深度归因）、阶段 `03`（`Pre-Norm vs Post-Norm` 受控对照实验框架，待实测填入）。

---

## 1. 现代语言模型全貌认知（阶段 01）

在进入代码实现前，先梳理现代大语言模型从原始语料到可用对话系统的端到端链路：

1. **核心流程**：**原始文本清洗与去重 → 分词（Tokenization，如 BPE）→ 自回归预训练（Pre-training，Next-Token Prediction）→ 后训练对齐（Post-training：SFT 指令微调 + DPO/RL 偏好与可验证奖励优化）→ 独立基准评估（Evaluation）→ 推理服务（Inference：KV Cache、采样解码与量化加速）**。
2. **五大要素的职责分工**：
   * **模型架构**（Attention / MLP / Norm / 位置编码）：决定表达能力上限、长上下文交互方式与并行度；
   * **训练数据**（规模、质量、去重与配比）：往往是能力上限与泛化表现的最强决定因素；
   * **优化方法**（`AdamW`、学习率调度、Warmup、梯度裁剪、初始化缩放）：决定训练是否稳定收敛以及同等算力下的 Loss 下限；
   * **计算系统**（混合精度 `bf16`、FlashAttention、`fused` 内核、多卡并行）：决定单位时间吞吐（`tok/s`）与显存上限；
   * **后训练**：把预训练学到的“续写能力”塑造成遵循指令、具备推理格式与安全边界的助手行为。
3. **本阶段聚焦边界**：通过单文件手写与实测，优先把 **Tokenization → Pre-training 前向/反向/优化 → Validation 评估 → Autoregressive 推理采样** 这一核心闭环彻底跑通并量化验证，再通过单变量改动检验架构设计（LayerNorm 位置）的实际影响。

---

## 2. 模型实现、Tensor Shape 与训练动力学（阶段 02）

### 2.1 架构与关键工程设计

模型代码位于 [`train_gpt2.py`](train_gpt2.py)，参考并精简自 `karpathy/build-nanogpt`，实例化配置为 `block_size=256, vocab_size=50304, n_layer=4, n_head=4, n_embd=256`（总计 **`16,102,912`** 参数）：

1. **词表 GPU 对齐**：GPT-2 官方词表为 `50,257`，模型实例化时填充至 `50,304`（`128 × 393`）以利 GPU 矩阵计算对齐；生成采样阶段显式截断 `logits[:, -1, :enc.n_vocab]`，杜绝采样到 `50257..50303` 空位导致解码异常。
2. **输入/输出权重共享（Weight Tying）**：`nn.Embedding(50304, 256)` 与无偏置 `nn.Linear(256, 50304, bias=False)` 在 PyTorch 中均以 `(50304, 256)` 布局存储权重，共享同一块内存直接节省约 **`12.88M`** 参数（减少近一半总参数量），并让输入词空间与输出相似度打分保持对称。
3. **Pre-Norm + 残差主干与缩放初始化**：每层 `Block` 执行 `x = x + attn(ln_1(x))` 与 `x = x + mlp(ln_2(x))`，保持残差主干不被归一化打断，反向传播梯度直达底层；同时通过 `_init_weights` 将所有权重统一初始化为 `std = 0.02`（覆写 PyTorch `Embedding` 默认 `std = 1.0`），并对每层写入残差主干的 2 个 `c_proj`（共 `2 * n_layer = 8` 处）按 $(2 \cdot n_{\text{layer}})^{-1/2}$ 缩至 `std ≈ 0.0071`，控制深层残差方差增长。
4. **参数分组优化**：通过 `p.dim() >= 2` 将 `16,089,088` 个 2D 矩阵权重分配 `weight_decay = 0.1`，将 `13,824` 个 1D 参数（`bias` 与 `LayerNorm`）设为 `weight_decay = 0.0`，采用 GPT-3 风格 `AdamW(betas=(0.9, 0.95), fused=True)` 与 **100 步线性 Warmup + 余弦退火（`6e-4 → 6e-5`）**。

### 2.2 全链路 Tensor Shape 追踪

固定单步 `B = 16, T = 256, C = 256, nh = 4, hs = 64, V = 50304`：

```text
原始文本 (1,115,394 chars)
  └─ tiktoken GPT-2 BPE ──> all_tokens (338,025,) ──> 90%/10% 切分: train (304,222,) / val (33,803,)
  └─ DataLoaderLite 切 buf (4,097,) ──> x: (16, 256), y: (16, 256) [y 较 x 右移 1 位]
  └─ wte(x) + wpe(pos) [广播] ──> (16, 256, 256)
  └─ 4 × Block:
       ├─ ln_1 ──> c_attn (16, 256, 768) ──> split Q,K,V 拆头 (16, 4, 256, 64)
       │    ──> FlashAttention (is_causal=True) ──> transpose+contiguous+view (16, 256, 256) ──> c_proj ──> + x
       └─ ln_2 ──> c_fc (16, 256, 1024) ──> GELU(tanh) ──> c_proj (16, 256, 256) ──> + x
  └─ ln_f ──> lm_head ──> logits: (16, 256, 50304)
  └─ view 拉平 (4096, 50304) vs (4096,) ──> F.cross_entropy ──> 标量 loss
```

### 2.3 单步数据与参数更新账本

* **单次更新数据量**：未启用梯度累积（`grad_accum_steps = 1`），单卡每步输入 `16 × 256 = 4,096` tokens；因纯自回归预训练无 Padding/Prompt 掩码（无 Loss Mask），有效监督目标同样为 **`4,096`** 个位置。
* **整轮训练量**：`max_steps = 1,000` 次 `optimizer.step()`，总计消费 **`4,096,000` tokens（4.10M）**。按 `DataLoaderLite` 绕回条件 `pos + 4097 > 304222`，精确每 **`74` 步** 完成 1 个 Epoch（`74 × 4096 = 303,104`，末尾 `1,118` 个尾巴 token 跳过），总计约 **`13.51` 轮**。
* **每次验证规模**：`val_loss_steps = min(20, max(1, (33803 - 1) // 4096)) = 8` 批，每次验证前调用 `val_loader.reset()`，在 `model.eval()`（切换层模式）与 `torch.no_grad()`（关闭自动求导建图、省显存）双重配合下固定评估 **`32,768` tokens**，`0` 次权重更新。
* **单步更新链**：`optimizer.zero_grad()`（清零 `.grad` 防累加）→ `with ctx: _, loss = model(x, y)` → `loss.backward()`（链式法则填 `.grad`）→ `clip_grad_norm_(1.0)`（按全局 L2 范数等比缩放防爆炸）→ `get_lr(step)` 写入 `param_groups` → `optimizer.step()`（更新 `m, v` 与权重）→ `torch.cuda.synchronize()`（等 GPU 算完再停表计时）。

---

## 3. Baseline（Pre-Norm）实测结果与现象归因

归档路径：[`results/baseline_prenorm/`](results/baseline_prenorm/)（含 [`config.json`](results/baseline_prenorm/config.json)、[`log.txt`](results/baseline_prenorm/log.txt)、[`samples.txt`](results/baseline_prenorm/samples.txt)）。

### 3.1 定量曲线与核心指标

| 指标 | 实测值 | 理论/基线对照与含义 |
| :--- | :---: | :--- |
| Step 0 Train / Val Loss | `10.8382` / `10.8364` | 精确贴合随机均匀初始化理论值 $\ln(50304) = 10.8258$ |
| Warmup 终点（Step 100）Val Loss | `6.0704` | 前 100 步红蓝曲线高度重合，主要学习高频词与基本标点 |
| **最佳 Val Loss** | **`5.0348`（Step 800）** | 随后在 Step 900 (`5.0502`) 与 Step 999 (`5.0508`) 轻微反弹 |
| 终点 Train Loss（Raw / MA-20） | `4.1038` / `4.0178` | 与终点 Val 之间拉开 **`1.0330`** 泛化差距 |
| 吞吐性能（RTX 5060, `bf16`） | ~80k–85k tok/s（~49 ms/step） | 1,000 步总训练时间约 50 秒；`grad norm` 除第 0 步 `6.30` 被裁剪保护外，全程稳定在 `0.8–1.5` |

![Baseline Pre-Norm Loss Curve](results/baseline_prenorm/loss_curve.png)

### 3.2 定性生成演进（固定 Prompt `"First Citizen:"`，Top-50，Seed=42）

| 阶段 | Val Loss | 生成特征摘要（完整文本见 `samples.txt`） |
| :--- | :---: | :--- |
| **Step 0** | `10.8364` | 完全随机的 GPT-2 互联网词表乱码碎片，无任何英语语法或剧本结构 |
| **Step 500** | `5.1925` | 稳定掌握全大写角色名 + 冒号 + 换行格式（`KING RICHARD II:`、`CAPULET:`），能生成简短通顺古英语短句 |
| **Step 999** | `5.0508` | 角色对话与标点节奏更连贯，高频出现符合语料风格的称谓与感叹（`sir / madam / lordship / Farewell`），但跨句长程逻辑仍弱 |

### 3.3 关键现象归因

1. **为什么 `Val Loss` 在 `5.03` 附近见底并轻度反弹（过拟合）？**
   * `16.10M` 总参数里有 **`12.88M` 集中在 `50,304` 词表嵌入层**，而 TinyShakespeare 训练集仅有 `304k` tokens（大量现代英文 BPE 词元从未出现）；在 1,000 步中同一份小文本被重复学习了 ~13.5 轮，模型后期开始记忆训练集局部短语而非提升未见剧目的泛化能力。
2. **为什么平滑 `Train Loss (MA-20)` 出现约 `74` 步的规律周期起伏？**
   * `DataLoaderLite` 采用顺序切片、未在 Epoch 间打乱；因 `304,222 ÷ 4,096 ≈ 74` 步正好是一轮，莎士比亚不同剧目片段的内在预测难度差异导致波峰波谷按固定周期重复出现。

---

## 4. 受控对照实验：`Pre-Norm` vs `Post-Norm`（阶段 03 · 待填入实测）

> *本节框架已按严格单变量对照设计就绪，待记录实验前预期假设并运行对照后填入完整数据与图表。*

* **研究问题**：在完全锁死模型参数量、初始权重、数据切分与总训练 Token 数的前提下，将 `Block.forward` 中 `LayerNorm` 从 **Pre-Norm** 改为 **Post-Norm**，如何影响训练稳定性（`grad norm`）、收敛速度、最佳 `Val Loss` 与生成质量？
* **唯一变量**：仅改 `Block.forward` 两行：
  * Baseline（Pre-Norm）：`x = x + self.attn(self.ln_1(x))`；`x = x + self.mlp(self.ln_2(x))`
  * 对照组（Post-Norm）：`x = self.ln_1(x + self.attn(x))`；`x = self.ln_2(x + self.mlp(x))`
* **锁死条件**：`4L-4H-256D`（保留 `ln_f` 确保总参数 `16,102,912` 与初始随机数流 100% 对齐，并在局限中注明末尾连续两层 Norm 的细节）、`seed=1337`、`B=16, T=256, max_steps=1000`（`4.10M` tokens）、`AdamW`、`bf16`。
* **实验前预期假设**：*(待实验开跑前记录)*
* **实测对比结果表**：*(待实验完成后填入 `Val Loss`、`Train Loss`、`Max/Mean Grad Norm`、生成样本与对比曲线图)*
* **结论与尚未确定的边界**：*(待实验完成后补全)*

---

## 5. 异常排错与可信度核验方法

在本项目调试与验证过程中，确立了“**不迷信单条下降 Loss 曲线，沿数据 → 中间值 → 梯度 → 参数变化逐段取证**”的核验习惯：

1. **防信息泄漏取证**：核对 `(x, y)` 解码右移 1 位；并通过“仅扰动 `x[:, -1]` 并断言 `logits[:, :-1]` 最大差值为 `0`”的单元测试验证因果掩码无泄漏。
2. **起跑线与数值健康**：核对 Step 0 Loss 是否贴近 $\ln(V)$；监控 `clip_grad_norm_` 返回的裁剪前 `norm` 与各层激活 `isfinite()`。
3. **参数真实更新验证**：通过 `.detach().clone()` 抓拍 `optimizer.step()` 前后差值或对比 `model_00500.pt` vs `model_00999.pt`，确认无因误用普通 `list/dict` 遗漏进优化器的参数层；必要时用“单 Batch 过拟合”隔离代码硬 bug 与数据/超参问题。
4. **当前工作局限**：基线仅在单一种子（`seed=1337`）与 1MB 小语料（大词表 50k）上运行，且架构为经典 GPT-2（绝对位置编码 + LayerNorm + GELU），后续将通过 `Pre-Norm vs Post-Norm` 对照（含 Warmup 敏感性）及现代组件对比进一步检验结论边界。
