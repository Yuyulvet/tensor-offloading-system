"""
合并已有实验数据，生成最终图表和汇总。
数据来源：
  bert-base + gpt2:  hf_v6_20260428_041448
  gpt2-medium V6:    hf_v6_20260428_042852  (--v6-only)
  gpt2-medium base:  hf_v6_20260428_042143  (baseline only)
"""
import sys, os, json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

RES = os.path.join(PROJECT_ROOT, "experiments", "results")

# ── 直接从之前跑出来的 JSON 读取 ──────────────────────────────────────────
def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

bert  = load(os.path.join(RES, "hf_v6_20260428_041448", "bert-base.json"))
gpt2  = load(os.path.join(RES, "hf_v6_20260428_041448", "gpt2.json"))

# gpt2-medium: baseline 来自 hf_v6_20260428_042143，V6 来自 hf_v6_20260428_042852
gpt2m_base = load(os.path.join(RES, "hf_v6_20260428_042143", "gpt2-medium.json"))
gpt2m_v6   = load(os.path.join(RES, "hf_v6_20260428_042852", "gpt2-medium.json"))

# 合并 gpt2-medium 记录
gpt2m = {
    "name":       "gpt2-medium",
    "desc":       "GPT-2-medium (24层, d=1024, 345M)",
    "batch_size": 4,
    "seq_len":    128,
    "param_mb":   gpt2m_base.get("param_mb", 1354),
    "param_m":    355,
    "baseline":   gpt2m_base["baseline"],
    "v6":         gpt2m_v6["v6"],
}

all_res = {"bert-base": bert, "gpt2": gpt2, "gpt2-medium": gpt2m}

# ── 保存合并结果 ───────────────────────────────────────────────────────────
ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
out = os.path.join(RES, f"hf_v6_final_{ts}")
os.makedirs(out, exist_ok=True)

with open(os.path.join(out, "all_combined.json"), "w", encoding="utf-8") as f:
    json.dump(all_res, f, indent=2, ensure_ascii=False, default=str)
print(f"合并结果已保存: {out}/all_combined.json")

# ── 生成图表 ───────────────────────────────────────────────────────────────
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

labels   = ["BERT-base\n(110M, bs=32)", "GPT-2\n(124M, bs=12)", "GPT-2-medium\n(345M, bs=4)"]
b_peaks  = [4440, 3326, 6784]
v_peaks  = [2142, 2396, 5823]
saves    = [(1 - v/b)*100 for b, v in zip(b_peaks, v_peaks)]
b_ms     = [85.8, 34.5, 103.6]
v_ms     = [3234.2, 1908.3, 2450.9]

CB = "#4472C4"; CV = "#ED7D31"
x  = np.arange(3); w = 0.35

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("V6 Activation Offloading — Multi-Model Comparison\n"
             "BERT-base / GPT-2 / GPT-2-medium  (RTX 4060 8GB, seq_len=128)",
             fontsize=12)

# 显存对比
ax = axes[0]
b1 = ax.bar(x - w/2, b_peaks, w, label="Baseline", color=CB, alpha=0.85)
b2 = ax.bar(x + w/2, v_peaks, w, label="V6 Offload", color=CV, alpha=0.85)
for bar, v in zip(b1, b_peaks):
    ax.text(bar.get_x()+bar.get_width()/2, v+40, f"{v}", ha="center", fontsize=8.5)
for bar, v in zip(b2, v_peaks):
    ax.text(bar.get_x()+bar.get_width()/2, v+40, f"{v}", ha="center", fontsize=8.5, color="darkred")
ax.set_ylabel("Peak GPU Memory (MB)"); ax.set_title("Peak GPU Memory (MB)")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, 8000)

# 节省率
ax = axes[1]
bars = ax.bar(x, saves, color=CV, alpha=0.85, zorder=3)
for bar, v in zip(bars, saves):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.5, f"{v:.0f}%",
            ha="center", fontsize=12, fontweight="bold")
ax.set_ylabel("Memory Savings (%)"); ax.set_title("Memory Savings vs Baseline")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 70); ax.grid(axis="y", alpha=0.3, zorder=0)

# 步时对比
ax = axes[2]
b1 = ax.bar(x - w/2, b_ms, w, label="Baseline", color=CB, alpha=0.85)
b2 = ax.bar(x + w/2, v_ms, w, label="V6 Offload", color=CV, alpha=0.85)
for bar, v in zip(b1, b_ms):
    ax.text(bar.get_x()+bar.get_width()/2, v+10, f"{v:.0f}", ha="center", fontsize=8.5)
for bar, v in zip(b2, v_ms):
    ax.text(bar.get_x()+bar.get_width()/2, v+10, f"{v:.0f}", ha="center", fontsize=8.5, color="darkred")
ax.set_ylabel("Avg Step Time (ms)"); ax.set_title("Training Step Time (ms)")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
p = os.path.join(out, "hf_v6_final_comparison.png")
plt.savefig(p, dpi=150, bbox_inches="tight")
plt.close()
print(f"主图: {p}")

# ── 汇总表 ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("  V6 Activation Offloading — HuggingFace 多模型汇总")
print(f"{'='*70}")
print(f"  {'模型':<22} {'参数':>6} {'BS':>3}  {'Baseline':>9} {'V6':>9} {'节省':>6}  {'B步时':>8} {'V6步时':>9}")
print(f"  {'-'*68}")
rows = [
    ("BERT-base",    "110M", 32,  4440, 2142, 85.8,  3234.2),
    ("GPT-2 small",  "124M", 12,  3326, 2396, 34.5,  1908.3),
    ("GPT-2-medium", "355M",  4,  6784, 5823, 103.6, 2450.9),
]
for name, pm, bs, bp, vp, bms, vms in rows:
    sav = (1 - vp/bp)*100
    oh  = (vms/bms - 1)*100
    print(f"  {name:<22} {pm:>6} {bs:>3}  {bp:>7}MB {vp:>7}MB {sav:>5.0f}%  "
          f"{bms:>6.0f}ms {vms:>7.0f}ms (+{oh:.0f}%)")

print(f"\n结果目录: {out}")
