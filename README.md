# NanoLLM: From-Scratch Mini GPT-2 & Controlled Experiments

从零搭建并训练的轻量级自回归语言模型（PyTorch，16.10M 参数，参考并精简自 [`karpathy/build-nanogpt`](https://github.com/karpathy/build-nanogpt)），完整覆盖 **BPE 分词与数据隔离 → Pre-Norm Transformer（Causal MHA / FlashAttention / GELU MLP / Weight Tying）→ 残差初始化缩放与分组 AdamW + 余弦退火 → 验证与 Top-50 自回归生成 → 受控对照实验**。

> 📄 **完整技术报告见：[REPORT.md](REPORT.md)**

---

## 1. 仓库结构

```text
.
├── train_gpt2.py                  # 单文件完整模型、轻量 DataLoader、训练/验证/生成主循环（335 行）
├── plot_loss.py                   # 从 log.txt 绘制 Train/Val Loss 曲线与最优验证点标注
├── input.txt                      # TinyShakespeare 语料（1.06 MB，338,025 GPT-2 BPE tokens）
├── requirements.txt               # Python 依赖说明
├── README.md                      # 项目记录（本文件）
├── REPORT.md                      # 阶段技术报告（含原理分析、现象归因与对照实验框架）
└── results/
    └── baseline_prenorm/          # Pre-Norm 基线归档（防后续对照实验覆盖）
        ├── config.json            # 完整配置、参数量与核心指标
        ├── log.txt                # 1,000 步训练与 11 次验证原始日志
        ├── loss_curve.png         # Train / Val Loss 曲线图
        └── samples.txt            # Step 0 / 500 / 999 固定种子生成样本
```

---

## 2. 运行环境与一键复现

* **实测硬件**：单卡 `NVIDIA GeForce RTX 5060 Laptop GPU`（开启 `bfloat16` 自动混合精度、TF32 与 `fused AdamW`，稳定吞吐 ~80k–85k tok/s，1,000 步耗时约 50 秒）
* **软件环境**：Windows + Python `3.10.22`、`torch==2.9.1+cu128`、`tiktoken==0.14.0`、`numpy==2.2.6`、`matplotlib==3.10.9`

```powershell
# 1. 创建虚拟环境并安装依赖（RTX 50 系显卡需 CUDA 12.8 版 PyTorch）
uv venv .venv --python 3.10
uv pip install --python .venv\Scripts\python.exe torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe tiktoken numpy matplotlib

# 2. 运行基线训练（自动读取同目录 input.txt，输出日志与 checkpoint 到 log/）
.\.venv\Scripts\python.exe train_gpt2.py

# 3. 绘制 Train / Val Loss 曲线到 log/loss_curve.png
.\.venv\Scripts\python.exe plot_loss.py
```

---

## 3. 开源代码与个人工作边界说明

* **框架与开源项目完成的部分**：
  * `train_gpt2.py` 的 GPT-2 架构与优化器组织参考并精简自 Andrej Karpathy 的 `build-nanogpt`（去掉多卡 DDP 与 FineWeb 大规模分片，改为单卡/CPU 通用轻量版）；
  * `tiktoken` 提供 GPT-2 BPE 分词编解码（词表 50,257）；
  * PyTorch 提供底层张量算子、`F.scaled_dot_product_attention`（FlashAttention）、自动求导引擎、`bfloat16` `autocast` 与 `fused AdamW`。
* **本人实际理解、检查、手写与验证的部分**：
  * 按真实执行调用链逐行读通并核验了 `train_gpt2.py` 全部 335 行代码与单步数据/梯度账本；
  * 脱离参考独立闭卷手写并排错通过了核心模块（`CausalSelfAttention`、`MLP`、`Block`）；
  * 独立配置本机 CUDA 12.8 环境，完成从原始文本分词、90%/10% 严格隔离训练、验证、存档到固定种子采样生成的全流程实测，并对曲线现象（起跑线理论校验、过拟合分化、74 步周期波浪）完成定量归因；
  * 正在基于本基线开展 `Pre-Norm vs Post-Norm` 受控对照实验（见第 6 节）。

---

## 4. 模型架构与关键 Tensor Shape

* **基线模型配置**：`block_size=256, vocab_size=50304`（对齐 128 倍数加速 GPU）, `n_layer=4, n_head=4, n_embd=256`（每头 `hs=64`）。
* **参数统计**：总参数量 **`16,102,912`（16.10M）**，其中输入词表 `wte` 与输出头 `lm_head` **权重共享**（省下约 `12.88M` 参数）；优化器按维度自动分组为 **2D 衰减组 `16,089,088`**（`weight_decay=0.1`）与 **1D 不衰减组 `13,824`**（`bias / LayerNorm`，`weight_decay=0.0`）。
* **主干数据流与关键 Shape（默认 `B=16, T=256, C=256, nh=4, hs=64, V=50304`）**：

| 阶段 | 模块 / 代码位置 | 输入 Shape | 输出 Shape | 关键机制说明 |
| :--- | :--- | :---: | :---: | :--- |
| 数据切片 | `DataLoaderLite.next_batch` | `(304222,)` | `x, y: (16, 256)` | 连续切 `B*T+1 = 4,097` tokens，`y` 较 `x` 右移 1 位，无 Loss Mask |
| 词与位置嵌入 | `wte(idx) + wpe(pos)` | `(16, 256)` | `(16, 256, 256)` | `pos_emb (256, 256)` 沿 Batch 维广播相加 |
| 注意力分支 | `ln_1` → `CausalSelfAttention` | `(16, 256, 256)` | `(16, 256, 256)` | `c_attn` 投影至 `(16, 256, 768)` → 拆 4 头 `(16, 4, 256, 64)` → `is_causal=True` 因果注意力 → `contiguous().view` 合并 + `c_proj` → **残差 `+ x`** |
| 前馈分支 | `ln_2` → `MLP` | `(16, 256, 256)` | `(16, 256, 256)` | `c_fc` 扩 4 倍至 `(16, 256, 1024)` → `GELU(tanh)` → `c_proj` 压回 `(16, 256, 256)` → **残差 `+ x`**（共叠 4 层） |
| 输出与损失 | `ln_f` → `lm_head` → `cross_entropy` | `(16, 256, 256)` | `logits: (16, 256, 50304)`<br>`loss: scalar` | 权重共享投影；拉平为 `(4096, 50304)` 与 `(4096,)` 计算平均交叉熵 |

---

## 5. Baseline（Pre-Norm）训练结果与初步分析

### 5.1 核心指标与 Loss 曲线

* **数据与训练量**：`input.txt` 共 `338,025` tokens，顺序切分为 `train = 304,222`（90%）与 `val = 33,803`（10%）；每步 `4,096` tokens，共 `1,000` 步（总计 `4,096,000` tokens，每 `74` 步为 1 轮，共约 `13.51` 个 Epoch）；验证集每次固定从头评测 `8` 批（`32,768` tokens）。
* **起跑线理论校验**：均匀随机初始化理论 Loss 为 $\ln(50304) = 10.8258$，实测第 0 步 **`train = 10.8382` / `val = 10.8364`**，验证了前向、交叉熵与 `_init_weights`（`std = 0.02` + 残差出口按 $1/\sqrt{2 \cdot n_{\text{layer}}}$ 缩放）链路无误。
* **收敛与过拟合读数**：`Val Loss` 在 **`step 800` 达到最低 `5.0348`**，终点 `step 999` 略微反弹至 **`5.0508`**；`Train Loss` 终点为 `4.1038`（20 步滑动平均 `4.0178`），泛化差距 **`Val - Train(MA-20) = 1.0330`**。

![Baseline Pre-Norm Loss Curve](results/baseline_prenorm/loss_curve.png)

### 5.2 同 Prompt 生成演进与初步分析

固定开头 `prompt = "First Citizen:"`、Top-50 采样、固定局部随机种子 `42`（完整原文见 [results/baseline_prenorm/samples.txt](results/baseline_prenorm/samples.txt)）：

* **Step 0（未训练，随机初始化）**：从 50,257 个 GPT-2 互联网词表中完全随机抽取无关联词元（如 `First Citizen: rejoice ... Victorian hints122 ... Launchpha529 ...`），无语法与格式概念。
* **Step 500（`val = 5.1925`）**：已清晰掌握莎士比亚剧本排版格式（全大写角色名 + 冒号 + 换行），出现真实剧中角色与短句雏形：
  > `KING RICHARD II:` / `CAPULET:` / `And we are the rest of him out at thy good. But, that shouldst be a man?`
* **Step 999（`val = 5.0508`）**：对话韵律、古英语代词（`thy / doth / madam / lordship / Farewell`）与标点衔接更自然，如：
  > `I say, sir, for, the hour? 'I am a little way from my goodly and by the world.` / `KING RICHARD II: ... Here, so much more! O, his lords, sir,--But so far on our brother. Farewell, Ay,`

**初步现象分析**：
1. **为何 `Val Loss` 停在 `5.03` 且后期反弹**：`16.10M` 参数模型（其中 `12.88M` 在 50k 词表嵌入层）在仅 `304k` tokens 上反复迭代 ~13.5 轮，模型容量与词表规模均远大于语料规模，出现典型小语料过拟合。
2. **为何 `Train Loss (MA-20)` 出现约 `74` 步的规律周期波浪**：`DataLoaderLite` 顺序循环切分未打乱，`304,222 ÷ 4,096 ≈ 74` 步恰好为 1 个 Epoch，莎士比亚不同剧目片段的预测难度差异在每一轮固定位置重复显现。

---

## 6. 受控对照实验：`Pre-Norm` vs `Post-Norm`（下一步补入）

* **状态**：🟡 Baseline（Pre-Norm）已完整归档至 `results/baseline_prenorm/`；即将按严格单变量控制开展 **Pre-Norm vs Post-Norm** 对照实验（仅修改 `Block.forward` 中 `LayerNorm` 的位置），补充预期假设、多维对比表、`Val Loss` 与 `grad norm` 对比曲线及结论。
