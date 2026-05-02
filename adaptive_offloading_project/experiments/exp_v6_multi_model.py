"""
V6 激活值 Offloading — 多模型对比实验
========================================
对比 Baseline vs V6 在不同模型架构下的 GPU 显存占用和训练速度。

模型：
  - Custom Transformer 6L-512   (自定义)
  - Custom Transformer 12L-768  (自定义)
  - DistilGPT-2  (6层, 82M)
  - GPT-2 small  (12层, 124M)

V6 策略：
  - 自定义模型  → AdaptiveActOffloadTrainer（逐层自适应 offload）
  - HuggingFace → FullActOffloadTrainer（全模型 saved_tensors_hooks offload）

用法：
    cd adaptive_offloading_project
    python experiments/exp_v6_multi_model.py
    python experiments/exp_v6_multi_model.py --model gpt2_small --no-plot
"""

import sys, os, time, json, traceback, argparse
from datetime import datetime
from typing import Dict, Any, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════════
# 0.  全局：禁用 SDPA 融合核（必须在 import torch 之后设置）
# ═══════════════════════════════════════════════════════════════════════════

def _disable_sdpa():
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

_disable_sdpa()


# ═══════════════════════════════════════════════════════════════════════════
# 1.  模型配置
# ═══════════════════════════════════════════════════════════════════════════

MODEL_CONFIGS: Dict[str, Dict] = {
    "custom_6l_512": {
        "type": "custom",
        "num_layers": 6, "d_model": 512, "vocab_size": 10000,
        "nhead": 8, "dim_feedforward": 2048,
        "batch_size": 64, "seq_len": 128, "num_batches": 50,
        "v6_memory_limit_gb": 0.3,   # 小于 pre-forward 内存 → hard_limit → 全层 offload
        "description": "Custom Transformer (6层, d=512)",
    },
    "custom_12l_768": {
        "type": "custom",
        "num_layers": 12, "d_model": 768, "vocab_size": 10000,
        "nhead": 12, "dim_feedforward": 3072,
        "batch_size": 48, "seq_len": 128, "num_batches": 50,
        "v6_memory_limit_gb": 1.5,   # pre-forward ~1.3GB → pressure≥0.85 → hard_limit
        "description": "Custom Transformer (12层, d=768)",
    },
    "distilgpt2": {
        "type": "huggingface", "path": "distilgpt2",
        "batch_size": 24, "seq_len": 128, "num_batches": 50,
        "description": "DistilGPT-2 (6层, d=768, 82M)",
    },
    "gpt2_small": {
        "type": "huggingface", "path": "gpt2",
        "batch_size": 8, "seq_len": 128, "num_batches": 50,
        "description": "GPT-2 small (12层, d=768, 124M)",
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# 2.  全模型激活 Offload Trainer（适用于任意 nn.Module）
# ═══════════════════════════════════════════════════════════════════════════

class FullActOffloadTrainer:
    """
    用 saved_tensors_hooks 对整个模型 forward 产生的所有 saved tensor
    做 CPU offload（pack → CPU，unpack → GPU）。
    不做逐层决策，直接最大化节省激活值显存。
    适用于 HuggingFace 等内部结构不方便拆解的模型。
    """

    def __init__(self, model: nn.Module, optimizer, criterion, device="cuda"):
        _disable_sdpa()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion

    def train_step(self, inputs: torch.Tensor, labels: torch.Tensor) -> Dict[str, Any]:
        inputs = inputs.to(self.device)
        labels = labels.to(self.device)
        self.model.train()

        self.optimizer.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        pack_bytes = [0]
        pack_count = [0]

        def _pack(t: torch.Tensor) -> torch.Tensor:
            pack_bytes[0] += t.nbytes
            pack_count[0] += 1
            return t.cpu()

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t.to(self.device)

        t0 = time.perf_counter()
        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            outputs = self.model(inputs)

        peak_fwd_mb = (
            torch.cuda.max_memory_allocated(self.device) / 1024 ** 2
            if torch.cuda.is_available() else 0.0
        )

        loss = self.criterion(outputs, labels)
        loss.backward()
        self.optimizer.step()
        step_ms = (time.perf_counter() - t0) * 1000.0

        gpu_mb = (
            torch.cuda.memory_allocated(self.device) / 1024 ** 2
            if torch.cuda.is_available() else 0.0
        )
        return {
            "loss": loss.item(),
            "gpu_current_mb": gpu_mb,
            "peak_fwd_mb": peak_fwd_mb,
            "offloaded_mb": pack_bytes[0] / 1024 ** 2,
            "pack_count": pack_count[0],
            "step_ms": step_ms,
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3.  模型创建工具
# ═══════════════════════════════════════════════════════════════════════════

class _LogitsWrapper(nn.Module):
    """提取 HuggingFace 模型的 .logits 输出。"""
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        out = self.model(x)
        return out.logits if hasattr(out, "logits") else out


def _create_hf_model(path: str) -> nn.Module:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import AutoConfig, AutoModelForSequenceClassification

    cfg = AutoConfig.from_pretrained(path)
    cfg.num_labels = 2
    if getattr(cfg, "pad_token_id", None) is None:
        cfg.pad_token_id = getattr(cfg, "eos_token_id", 0) or 0

    model = AutoModelForSequenceClassification.from_pretrained(path, config=cfg)
    return _LogitsWrapper(model)


class _CustomWrapper(nn.Module):
    """将 TransformerClassifier 暴露给 TransformerStructureDetector。"""
    def __init__(self, base):
        super().__init__()
        self.add_module("embedding", base.embedding)
        self.add_module("pos_encoder", base.pos_encoder)
        self.add_module("transformer_encoder", base.transformer_encoder)
        self.add_module("dropout", base.dropout)
        self.add_module("fc", base.fc)
        self.d_model = base.d_model
        # 别名供 detector 识别
        self.embed_tokens = base.embedding
        self.layers = base.transformer_encoder.layers
        self.fc_head = base.fc

    def forward(self, x: torch.Tensor):
        import math
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        x = x.transpose(0, 1)
        x = self.transformer_encoder(x)
        x = x.transpose(0, 1)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.fc(x)


def create_model(name: str, cfg: Dict) -> nn.Module:
    if cfg["type"] == "custom":
        from baseline_system.models.transformer import TransformerClassifier
        m = TransformerClassifier(
            vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
            nhead=cfg["nhead"], num_layers=cfg["num_layers"],
            num_classes=2, max_len=cfg["seq_len"], dropout=0.1,
        )
        return _CustomWrapper(m)
    else:
        return _create_hf_model(cfg["path"])


# ═══════════════════════════════════════════════════════════════════════════
# 4.  数据加载器
# ═══════════════════════════════════════════════════════════════════════════

def _dataloader(cfg: Dict):
    from baseline_system.data.dataset import create_dummy_dataloaders
    n = (cfg["num_batches"] + 2) * cfg["batch_size"]
    loader, _, _ = create_dummy_dataloaders(
        batch_size=cfg["batch_size"], num_samples=n, seq_len=cfg["seq_len"]
    )
    return loader


# ═══════════════════════════════════════════════════════════════════════════
# 5.  显存工具
# ═══════════════════════════════════════════════════════════════════════════

def _clear():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def _peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0.0

def _reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def _gpu_mb() -> float:
    return torch.cuda.memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0.0


# ═══════════════════════════════════════════════════════════════════════════
# 6.  Baseline 训练
# ═══════════════════════════════════════════════════════════════════════════

def run_baseline(model: nn.Module, loader, num_batches: int) -> Dict:
    model = model.cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    r = {
        "status": "success", "memory_curve": [],
        "peak_memory_mb": 0.0, "avg_memory_mb": 0.0,
        "total_time_s": 0.0, "avg_step_time_ms": 0.0,
        "param_count": sum(p.numel() for p in model.parameters()),
        "error": None,
    }
    peaks, times = [], []
    t0 = time.time()
    try:
        model.train()
        for i, (inp, lbl) in enumerate(loader):
            if i >= num_batches:
                break
            _reset_peak()
            t1 = time.perf_counter()
            inp, lbl = inp.cuda(), lbl.cuda()
            opt.zero_grad()
            out = model(inp)
            loss = crit(out, lbl)
            loss.backward()
            opt.step()
            ms = (time.perf_counter() - t1) * 1000
            pk = _peak_mb()
            peaks.append(pk)
            times.append(ms)
            r["memory_curve"].append({"step": i, "gpu_peak_mb": pk, "step_time_ms": ms})
            _clear()
    except RuntimeError as e:
        r["status"] = "oom" if "out of memory" in str(e).lower() else "error"
        r["error"] = str(e)
        traceback.print_exc()
    except Exception as e:
        r["status"] = "error"; r["error"] = str(e); traceback.print_exc()
    r["total_time_s"] = time.time() - t0
    r["peak_memory_mb"] = max(peaks) if peaks else 0.0
    r["avg_memory_mb"] = sum(peaks) / len(peaks) if peaks else 0.0
    r["avg_step_time_ms"] = sum(times) / len(times) if times else 0.0
    del model, opt, crit
    _clear()
    return r


# ═══════════════════════════════════════════════════════════════════════════
# 7.  V6 训练（自适应 or 全量 offload）
# ═══════════════════════════════════════════════════════════════════════════

def run_v6(model: nn.Module, loader, num_batches: int,
           model_type: str, memory_limit_gb: Optional[float]) -> Dict:
    """
    model_type == 'custom'       → AdaptiveActOffloadTrainer（逐层自适应）
    model_type == 'huggingface'  → FullActOffloadTrainer（全模型 hooks）
    """
    r = {
        "status": "success", "v6_mode": model_type,
        "memory_curve": [],
        "peak_memory_mb": 0.0, "avg_memory_mb": 0.0,
        "total_time_s": 0.0, "avg_step_time_ms": 0.0,
        "avg_offloaded_mb": 0.0, "avg_pack_count": 0.0,
        "param_count": sum(p.numel() for p in model.parameters()),
        "error": None,
    }

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()

    try:
        if model_type == "custom":
            from adaptive_offloading_system.training.trainer_adaptive_v6 import (
                AdaptiveActOffloadTrainer,
            )
            trainer = AdaptiveActOffloadTrainer(
                model=model, optimizer=opt, criterion=crit,
                device="cuda", memory_limit_gb=memory_limit_gb,
                low_pressure_threshold=0.40, high_pressure_threshold=0.85,
                profile_steps=10, verbose=True,
            )
        else:
            trainer = FullActOffloadTrainer(model=model, optimizer=opt,
                                             criterion=crit, device="cuda")
    except Exception as e:
        r["status"] = "error"; r["error"] = f"Trainer 创建失败: {e}"
        return r

    peaks, times, off_mbs, pack_cnts = [], [], [], []
    # 只统计 offloading 阶段（跳过 profiling 步，那些步不做 offload，等于 baseline）
    peaks_offload, times_offload = [], []
    t0 = time.time()
    try:
        for i, (inp, lbl) in enumerate(loader):
            if i >= num_batches:
                break
            _reset_peak()
            sr = trainer.train_step(inp, lbl)
            pk = _peak_mb()
            peaks.append(pk)
            ms = sr.get("step_ms", sr.get("total_time_ms", 0.0))
            times.append(ms)
            strategy = sr.get("strategy", "full")
            off_mbs.append(sr.get("offloaded_mb", 0.0))
            pack_cnts.append(sr.get("pack_count", 0))
            r["memory_curve"].append({
                "step": i,
                "gpu_peak_mb": pk,
                "step_time_ms": ms,
                "offloaded_mb": sr.get("offloaded_mb", 0.0),
                "pack_count": sr.get("pack_count", 0),
                "strategy": strategy,
                "n_offload_layers": sr.get("n_offload_layers", -1),
            })
            # profiling 步骤以全精度运行（等同 baseline），不纳入 offload 统计
            if strategy != "profiling":
                peaks_offload.append(pk)
                times_offload.append(ms)
            _clear()
    except RuntimeError as e:
        r["status"] = "oom" if "out of memory" in str(e).lower() else "error"
        r["error"] = str(e); traceback.print_exc()
    except Exception as e:
        r["status"] = "error"; r["error"] = str(e); traceback.print_exc()

    r["total_time_s"] = time.time() - t0
    # 用 offloading 阶段的峰值（排除 profiling 步的基线级峰值）
    stat_peaks = peaks_offload if peaks_offload else peaks
    stat_times = times_offload if times_offload else times
    r["peak_memory_mb"] = max(stat_peaks) if stat_peaks else 0.0
    r["avg_memory_mb"] = sum(stat_peaks) / len(stat_peaks) if stat_peaks else 0.0
    r["avg_step_time_ms"] = sum(stat_times) / len(stat_times) if stat_times else 0.0
    r["avg_offloaded_mb"] = sum(off_mbs) / len(off_mbs) if off_mbs else 0.0
    r["avg_pack_count"] = sum(pack_cnts) / len(pack_cnts) if pack_cnts else 0.0

    del trainer, model, opt, crit
    _clear()
    return r


# ═══════════════════════════════════════════════════════════════════════════
# 8.  单模型实验
# ═══════════════════════════════════════════════════════════════════════════

def run_single(name: str, cfg: Dict) -> Dict:
    print(f"\n{'='*68}")
    print(f"  {name}  —  {cfg['description']}")
    print(f"{'='*68}")
    result = {
        "model_name": name,
        "description": cfg["description"],
        "config": {k: v for k, v in cfg.items() if k != "description"},
        "timestamp": datetime.now().isoformat(),
        "experiments": {},
    }
    loader = _dataloader(cfg)
    nb = cfg["num_batches"]

    # ── Baseline ──
    print(f"\n[1/2] Baseline …")
    _clear()
    m = create_model(name, cfg)
    br = run_baseline(m, loader, nb)
    result["experiments"]["baseline"] = br
    if br["status"] == "success":
        print(f"  OK  Peak={br['peak_memory_mb']:.0f} MB  "
              f"Avg step={br['avg_step_time_ms']:.1f} ms")
    else:
        print(f"  {br['status'].upper()}  {br['error']}")
    _clear()

    # ── V6 ──
    print(f"\n[2/2] V6 Activation Offload …")
    _clear()
    m = create_model(name, cfg)
    vr = run_v6(m, loader, nb,
                model_type=cfg["type"],
                memory_limit_gb=cfg.get("v6_memory_limit_gb"))
    result["experiments"]["v6"] = vr
    if vr["status"] == "success":
        b_peak = br.get("peak_memory_mb", 0)
        saving = (1 - vr["peak_memory_mb"] / b_peak) * 100 if b_peak else 0
        overhead = ((vr["avg_step_time_ms"] / br["avg_step_time_ms"]) - 1) * 100 \
            if br.get("avg_step_time_ms", 0) > 0 else 0
        print(f"  OK  Peak={vr['peak_memory_mb']:.0f} MB  "
              f"(节省 {saving:.0f}%)  "
              f"Avg step={vr['avg_step_time_ms']:.1f} ms  "
              f"(开销 +{overhead:.0f}%)")
        print(f"       Avg offloaded={vr['avg_offloaded_mb']:.0f} MB/step  "
              f"pack_count={vr['avg_pack_count']:.0f}")
    else:
        print(f"  {vr['status'].upper()}  {vr['error']}")
    _clear()
    return result


# ═══════════════════════════════════════════════════════════════════════════
# 9.  可视化
# ═══════════════════════════════════════════════════════════════════════════

def plot_results(all_results: Dict, out_dir: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  (matplotlib 未安装，跳过图表)")
        return

    os.makedirs(out_dir, exist_ok=True)

    names, b_peaks, v_peaks, b_times, v_times, mem_saves = [], [], [], [], [], []
    for mn, mr in all_results.items():
        b = mr["experiments"].get("baseline", {})
        v = mr["experiments"].get("v6", {})
        if b.get("status") != "success":
            continue
        names.append(mn.replace("custom_", "C-").replace("gpt2_small", "GPT-2").replace("distilgpt2", "DGPT-2"))
        bp = b["peak_memory_mb"]
        vp = v.get("peak_memory_mb", 0) if v.get("status") == "success" else 0
        b_peaks.append(bp)
        v_peaks.append(vp)
        b_times.append(b["avg_step_time_ms"])
        v_times.append(v.get("avg_step_time_ms", 0) if v.get("status") == "success" else 0)
        mem_saves.append((1 - vp / bp) * 100 if bp and vp else 0)

    if not names:
        return

    x = np.arange(len(names))
    w = 0.35
    colors = {"baseline": "#4472C4", "v6": "#ED7D31"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("V6 Activation Offloading — Multi-Model Comparison\n(RTX 4060 8GB)", fontsize=13)

    # 显存对比
    ax = axes[0]
    b1 = ax.bar(x - w/2, b_peaks, w, label="Baseline", color=colors["baseline"], alpha=0.85)
    b2 = ax.bar(x + w/2, v_peaks, w, label="V6 Offload", color=colors["v6"], alpha=0.85)
    ax.set_ylabel("Peak GPU Memory (MB)")
    ax.set_title("Peak GPU Memory")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=12, fontsize=9)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(b1, b_peaks):
        ax.text(bar.get_x() + bar.get_width()/2, val + 20, f"{val:.0f}", ha="center", fontsize=8)
    for bar, val in zip(b2, v_peaks):
        if val:
            ax.text(bar.get_x() + bar.get_width()/2, val + 20, f"{val:.0f}", ha="center", fontsize=8, color="darkred")

    # 显存节省率
    ax = axes[1]
    bars = ax.bar(x, mem_saves, color=colors["v6"], alpha=0.85)
    ax.set_ylabel("Memory Savings (%)")
    ax.set_title("Memory Savings vs Baseline")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=12, fontsize=9)
    ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 100)
    for bar, val in zip(bars, mem_saves):
        ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.0f}%", ha="center", fontsize=9, fontweight="bold")

    # 步时对比
    ax = axes[2]
    b1 = ax.bar(x - w/2, b_times, w, label="Baseline", color=colors["baseline"], alpha=0.85)
    b2 = ax.bar(x + w/2, v_times, w, label="V6 Offload", color=colors["v6"], alpha=0.85)
    ax.set_ylabel("Avg Step Time (ms)")
    ax.set_title("Training Step Time")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=12, fontsize=9)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(b1, b_times):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f"{val:.0f}", ha="center", fontsize=8)
    for bar, val in zip(b2, v_times):
        if val:
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f"{val:.0f}", ha="center", fontsize=8, color="darkred")

    plt.tight_layout()
    p = os.path.join(out_dir, "v6_multi_model_comparison.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  图表 → {p}")

    # 曲线图（每个模型）
    for mn, mr in all_results.items():
        b = mr["experiments"].get("baseline", {})
        v = mr["experiments"].get("v6", {})
        if b.get("status") != "success":
            continue
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
        fig.suptitle(f"{mn}  —  {mr['description']}", fontsize=12)

        bc = b.get("memory_curve", [])
        vc = v.get("memory_curve", [])

        ax1.plot([c["step"] for c in bc], [c["gpu_peak_mb"] for c in bc],
                 color=colors["baseline"], label="Baseline", linewidth=2)
        if vc:
            ax1.plot([c["step"] for c in vc], [c["gpu_peak_mb"] for c in vc],
                     color=colors["v6"], label="V6 Offload", linewidth=2)
        ax1.set_ylabel("GPU Peak Memory (MB)"); ax1.legend(); ax1.grid(alpha=0.3)

        ax2.plot([c["step"] for c in bc], [c["step_time_ms"] for c in bc],
                 color=colors["baseline"], label="Baseline", linewidth=2)
        if vc:
            ax2.plot([c["step"] for c in vc if c["step_time_ms"] > 0],
                     [c["step_time_ms"] for c in vc if c["step_time_ms"] > 0],
                     color=colors["v6"], label="V6 Offload", linewidth=2)
        ax2.set_xlabel("Step"); ax2.set_ylabel("Step Time (ms)"); ax2.legend(); ax2.grid(alpha=0.3)

        plt.tight_layout()
        cp = os.path.join(out_dir, f"curve_{mn}.png")
        plt.savefig(cp, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  曲线 → {cp}")


# ═══════════════════════════════════════════════════════════════════════════
# 10. 主入口
# ═══════════════════════════════════════════════════════════════════════════

def _summary_line(mn, mr):
    b = mr["experiments"].get("baseline", {})
    v = mr["experiments"].get("v6", {})
    bs, vs = b.get("status", ""), v.get("status", "")
    bp = b.get("peak_memory_mb", 0) if bs == "success" else 0
    vp = v.get("peak_memory_mb", 0) if vs == "success" else 0
    bt = b.get("avg_step_time_ms", 0)
    vt = v.get("avg_step_time_ms", 0)
    mem_save = f"{(1-vp/bp)*100:.0f}%" if bp and vp else "-"
    overhead  = f"+{(vt/bt-1)*100:.0f}%" if bt and vt else "-"
    b_str = f"{bp:.0f}MB" if bp else ("OOM" if bs == "oom" else "ERR")
    v_str = f"{vp:.0f}MB" if vp else ("OOM" if vs == "oom" else "ERR")
    bt_s  = f"{bt:.0f}ms"  if bt else "-"
    vt_s  = f"{vt:.0f}ms"  if vt else "-"
    return (f"{mn:<22} {b_str:>8} {v_str:>8} {mem_save:>8}  "
            f"{bt_s:>7} {vt_s:>8} {overhead:>7}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None,
                        help="单独测某个模型, 例如 gpt2_small")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"\nGPU: {p.name}  总显存: {p.total_memory/1024**3:.1f} GB")
    else:
        print("\n⚠  CUDA 不可用，将在 CPU 上运行")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output or os.path.join(
        PROJECT_ROOT, "experiments", "results", f"v6_multi_model_{ts}"
    )
    os.makedirs(out_dir, exist_ok=True)
    print(f"输出目录: {out_dir}\n")

    models = (
        {args.model: MODEL_CONFIGS[args.model]}
        if args.model else MODEL_CONFIGS
    )

    all_results: Dict[str, Any] = {}
    for mname, cfg in models.items():
        try:
            r = run_single(mname, cfg)
            all_results[mname] = r
            jp = os.path.join(out_dir, f"{mname}.json")
            with open(jp, "w", encoding="utf-8") as f:
                json.dump(r, f, indent=2, ensure_ascii=False, default=str)
            print(f"  → {jp}")
        except Exception as e:
            print(f"! {mname} 整体出错: {e}")
            traceback.print_exc()
            all_results[mname] = {"model_name": mname, "error": str(e), "experiments": {}}

    # 全量 JSON
    with open(os.path.join(out_dir, "all_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # 图表
    if not args.no_plot:
        print("\n生成图表…")
        try:
            plot_results(all_results, out_dir)
        except Exception as e:
            print(f"  图表失败: {e}")

    # 汇总表
    print(f"\n{'='*80}")
    print("  V6 多模型对比汇总")
    print(f"{'='*80}")
    hdr = f"{'模型':<22} {'B峰值':>8} {'V6峰值':>8} {'节省':>8}  {'B步时':>7} {'V6步时':>8} {'开销':>7}"
    print(hdr)
    print("-" * 80)
    for mn, mr in all_results.items():
        if "experiments" in mr and mr["experiments"]:
            print(_summary_line(mn, mr))
        else:
            print(f"{mn:<22} ERROR: {mr.get('error', '')}")

    print(f"\n完成！结果目录: {out_dir}")


if __name__ == "__main__":
    main()
