"""Plot the archived CSV files. No training or checkpoints needed."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import font_manager, lines, pyplot as plt, ticker

from compare import ROOT, TABLES, NORMS, STEPS, load, read

fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
             if f in fonts), "DejaVu Sans")
INK, MUTED, GRID = "#132F42", "#486178", "#DDE7EF"
styles = {"pre": ("#115BB1", "o"), "post": ("#B74613", "s")}
plt.rcParams.update({"font.family": [font, "DejaVu Sans"], "font.size": 11, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "ytick.major.size": 0,
    "xtick.major.size": 0, "text.color": INK, "axes.titleweight": "bold", "axes.titlecolor": INK})
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
runs = {m: load(m)[2:] for m in NORMS}

def panel(title, subtitle, rows=2):
    fig, axes = plt.subplots(rows, 2, figsize=(13.2, 2.93 * rows + 2.6), squeeze=False)
    fig.subplots_adjust(left=.077, right=.952, bottom=.115, top=1-1.77/fig.get_figheight(), wspace=.21, hspace=.6)
    fig.text(.045, 1-.57/fig.get_figheight(), title, weight="bold", fontsize=21)
    fig.text(.046, 1-1.01/fig.get_figheight(), subtitle, color=MUTED, fontsize=11.5)
    fig.legend([lines.Line2D([], [], color=c, marker=s, lw=2.4) for c, s in styles.values()],
               ["Pre-Norm", "Post-Norm"], loc="upper right", bbox_to_anchor=(.964, .97), ncol=2, frameon=False)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_axisbelow(True)
    return fig, axes


def draw(ax, x, y, mode, dots=True):
    c, marker = styles[mode]
    ax.plot(x, y, color=c, lw=2.2, marker=marker if dots else None, markersize=4.8,
            markeredgecolor="white", markeredgewidth=.6)


def finish(fig, name, footer):
    fig.text(.046, .029, footer, color=MUTED, fontsize=10.5)
    fig.savefig(OUT / (name + ".png"), dpi=145, facecolor="white")
    plt.close(fig)


def label(ax, title, layers=False):
    ax.set_title(title, loc="left", pad=10)
    if layers:
        ax.set_xticks([1, *range(2, 17, 2)])
        ax.set_xlabel("Block 序号")
    else:
        ax.set_xlabel("已完成的更新步数")


def losses():
    fig, a = panel("16 层 GPT  |  相同预算下的学习进度", "两组训练 1,000 步。训练曲线用 20 步移动平均，验证曲线每 100 步评估一次。")
    steps = list(range(100,1001,100))
    for m in NORMS:
        t, g, v, _ = runs[m]
        draw(a[0,0], np.arange(20,1001), np.convolve(t, np.ones(20)/20, mode="valid"), m, False)
        draw(a[0,1], steps, [v[s] for s in steps], m)
        draw(a[1,0], steps, [np.diff(t[s-100:s]).std() for s in steps], m)
        draw(a[1,1], steps, [100*np.mean(g[s-100:s] > 1) for s in steps], m)
    for ax, title in zip(a.flat, ("训练损失", "验证损失  /  第 100 步起", "每 100 步内相邻训练损失差的标准差", "每 100 步中触发梯度裁剪的比例（%）")):
        label(ax, title)
    finish(fig, "loss", "两组每次验证均使用相同的 32,768 个预测位置。损失波动还会受每批文本内容影响。")


def states():
    fig, a = panel("16 层 GPT  |  残差流如何变化？", "第 1,000 步，固定验证集第一批。每个点代表一个 Block，取 4,096 个位置的均值。")
    for m in NORMS:
        rms, cos, rel, _ = runs[m][3][1000]
        for ax, y in zip(a.flat, (rms, cos, rel, cos[1:])):
            draw(ax, range(17-len(y),17), y, m)
    for ax, title in zip(a.flat, ("输出尺度 RMS", "输入与输出的余弦相似度", "相对改变量  ||输出 − 输入|| / ||输入||", "相似度局部放大  /  第 3 至 12 层")):
        label(ax, title, True)
    a[1,0].set_yscale("log")
    a[1,1].set_xlim(2.85,12.15)
    a[1,1].set_xticks(range(3,13))
    a[1,1].set_ylim(.90,1.002)
    finish(fig, "states", "第 1 层输入为词与位置嵌入之和，末层在最终 LayerNorm 前取值。左下使用对数轴，右下放大右上的局部。")


def grads():
    fig, a = panel("16 层 GPT  |  哪些层的梯度很小？", "前 3 幅图是固定验证批次的损失对每层输出的梯度 L2 范数。右下展示层间的差距。")
    for ax, step in zip(a.flat, (100, 600, 1000)):
        for m in NORMS:
            draw(ax, range(1,17), runs[m][3][step][3], m)
        label(ax, f"更新 {step:,} 步后", True)
        ax.set_yscale("log")
    low, high = zip(*(ax.get_ylim() for ax in list(a.flat)[:3]))
    for ax in list(a.flat)[:3]:
        ax.set_ylim(min(low), max(high))
    steps = [s for s in STEPS if s != 999]
    for m in NORMS:
        values = [runs[m][3][s][3] for s in steps]
        draw(a[1,1], steps, [max(g)/min(g) for g in values], m)
    label(a[1,1], "各层梯度最大值与最小值之比")
    a[1,1].set_yscale("log")
    finish(fig, "grads", "所有纵轴为对数刻度。这里只比较各层隐藏状态的梯度，训练时的梯度裁剪作用于全模型参数。")


def bypass():
    fig, a = panel("16 层 GPT  |  单独跳过某一层的代价", "每次只跳过一个完整 Block，再恢复模型。正值表示跳过后验证损失上升，负值表示下降。")
    rows = read(TABLES / "bypass.csv")
    for j, mode in enumerate(NORMS):
        values = [float(r["loss_increase"]) for r in rows if r["norm"] == mode]
        for i, (start,end) in enumerate(((1,16), (3,16) if j==0 else (1,15))):
            ax = a[i,j]
            ax.bar(range(start,end+1), values[start-1:end], color=styles[mode][0], width=.65)
            ax.axhline(0, color=MUTED, lw=.9)
            label(ax, mode.title()+"-Norm  /  "+("全部层" if not i else f"放大第 {start} 至 {end} 层"), True)
            ax.set_xticks([start, *[k for k in range(start+1,end) if k%2==0],end])
            ax.set_xlim(start-.7,end+.7)
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2g"))
    finish(fig, "bypass", "纵轴为跳过该层后的验证损失减去完整模型的验证损失。四幅图纵轴范围不同，具体数值见 bypass.csv。")


if __name__ == "__main__":
    losses()
    states()
    grads()
    bypass()
