import math
import os
import numpy as np
import matplotlib.pyplot as plt

base_dir = os.path.dirname(os.path.abspath(__file__))
log_path = os.path.join(base_dir, "log", "log.txt")
out_path = os.path.join(base_dir, "log", "loss_curve.png")

train_steps, train_losses = [], []
val_steps, val_losses = [], []

with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != 3:
            continue
        step, split, val = int(parts[0]), parts[1], float(parts[2])
        if split == "train":
            train_steps.append(step)
            train_losses.append(val)
        elif split == "val":
            val_steps.append(step)
            val_losses.append(val)

train_steps = np.array(train_steps)
train_losses = np.array(train_losses)
val_steps = np.array(val_steps)
val_losses = np.array(val_losses)

# 20-step moving average for smoother train curve
window = 20
if len(train_losses) >= window:
    kernel = np.ones(window) / window
    smooth_train = np.convolve(train_losses, kernel, mode="valid")
    smooth_steps = train_steps[window - 1:]
else:
    smooth_train, smooth_steps = train_losses, train_steps

best_idx = int(np.argmin(val_losses))
best_step, best_val = int(val_steps[best_idx]), float(val_losses[best_idx])
init_theory = math.log(50304)

fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
ax.plot(train_steps, train_losses, color="#3b82f6", alpha=0.25, linewidth=1.0, label="Train Loss (raw)")
ax.plot(smooth_steps, smooth_train, color="#1d4ed8", linewidth=2.0, label=f"Train Loss (MA-{window})")
ax.plot(val_steps, val_losses, color="#dc2626", marker="o", markersize=5, linewidth=2.2, label="Val Loss")

ax.axhline(init_theory, color="#6b7280", linestyle="--", linewidth=1.1, label=f"Random Init ln(50304) = {init_theory:.2f}")
ax.axvline(100, color="#9ca3af", linestyle=":", linewidth=1.1, label="Warmup End (step 100)")

ax.scatter([best_step], [best_val], color="#dc2626", s=70, zorder=5)
ax.annotate(
    f"Best Val: {best_val:.4f} (step {best_step})",
    xy=(best_step, best_val),
    xytext=(best_step - 270, best_val + 1.05),
    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
    fontsize=9.5,
    fontweight="bold",
    color="#991b1b",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=0.9),
)

ax.set_title("GPT-2 Mini (16.10M) on TinyShakespeare — Train vs Val Loss", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Training Step (4,096 tokens / step)", fontsize=10.5)
ax.set_ylabel("Cross-Entropy Loss", fontsize=10.5)
ax.set_xlim(-15, max(train_steps[-1], val_steps[-1]) + 15)
ax.set_ylim(3.2, 11.4)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9)

fig.text(
    0.5, 0.01,
    f"Config: 4L-4H-256D | vocab=50304 | B=16, T=256 | max_lr=6e-4 -> 6e-5 | Init Val={val_losses[0]:.4f} | Final Val={val_losses[-1]:.4f}",
    ha="center", fontsize=8.5, color="#4b5563",
)
plt.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out_path)
plt.close(fig)

print(f"Saved: {out_path}")
print(f"Train points: {len(train_losses)} | Val points: {len(val_losses)}")
print(f"Init train={train_losses[0]:.4f}, val={val_losses[0]:.4f}")
print(f"Best val={best_val:.4f} at step {best_step}")
print(f"Final train={train_losses[-1]:.4f}, val={val_losses[-1]:.4f} | gap={val_losses[-1] - smooth_train[-1]:.4f}")
