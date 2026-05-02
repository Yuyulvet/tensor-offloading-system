"""
V6 激活值 Offloading — HuggingFace 多模型实验
==============================================
对 BERT / GPT 系列模型对比 Baseline vs V6。
全部使用 FullActOffload（saved_tensors_hooks 对整个 forward）。

本地缓存模型：
  BERT: prajjwal1/bert-tiny  prajjwal1/bert-small  bert-base-uncased
  GPT:  distilgpt2           gpt2                  gpt2-medium

用法：
    python experiments/exp_hf_v6.py
    python experiments/exp_hf_v6.py --model gpt2
"""
import sys, os, time, json, traceback, argparse
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# 必须在 CUDA 初始化前设置，解决 Windows WDDM 显存碎片问题
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ── 必须禁用 SDPA 融合核 ──────────────────────────────────────────────────
if torch.cuda.is_available():
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ═══════════════════════════════════════════════════════════════════════════
# 模型配置
# ═══════════════════════════════════════════════════════════════════════════
MODEL_CONFIGS = {
    "bert-base": {
        "path": "bert-base-uncased",
        "batch_size": 32, "seq_len": 128, "num_steps": 50,
        "desc": "BERT-base (12层, d=768, 110M)",
    },
    "gpt2": {
        "path": "gpt2",
        "batch_size": 12, "seq_len": 128, "num_steps": 50,
        "desc": "GPT-2 small (12层, d=768, 124M)",
    },
    "gpt2-medium": {
        "path": "gpt2-medium",
        "batch_size": 4, "seq_len": 128, "num_steps": 50,
        "desc": "GPT-2-medium (24层, d=1024, 345M)",
    },
}

# ═══════════════════════════════════════════════════════════════════════════
# 模型加载
# ═══════════════════════════════════════════════════════════════════════════
class _Logits(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        out = self.m(x)
        return out.logits if hasattr(out, "logits") else out[0]


def load_model(path: str) -> nn.Module:
    from transformers import AutoConfig, AutoModelForSequenceClassification
    cfg = AutoConfig.from_pretrained(path)
    cfg.num_labels = 2
    if getattr(cfg, "pad_token_id", None) is None:
        cfg.pad_token_id = getattr(cfg, "eos_token_id", 0) or 0
    m = AutoModelForSequenceClassification.from_pretrained(path, config=cfg)
    return _Logits(m)


# ═══════════════════════════════════════════════════════════════════════════
# 数据（随机整数 token）
# ═══════════════════════════════════════════════════════════════════════════
def make_batch(bs, seq_len, vocab_size=30522):
    x = torch.randint(0, vocab_size, (bs, seq_len))
    y = torch.randint(0, 2, (bs,))
    return x, y


# ═══════════════════════════════════════════════════════════════════════════
# GPU 工具
# ═══════════════════════════════════════════════════════════════════════════
def _peak(): return torch.cuda.max_memory_allocated() / 1024**2
def _reset(): torch.cuda.reset_peak_memory_stats()
def _clear(): torch.cuda.empty_cache(); torch.cuda.synchronize()


# ═══════════════════════════════════════════════════════════════════════════
# Baseline
# ═══════════════════════════════════════════════════════════════════════════
def run_baseline(model, bs, seq_len, num_steps):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    curve, peaks, times = [], [], []

    try:
        model.train()
        for i in range(num_steps):
            x, y = make_batch(bs, seq_len)
            x, y = x.to(DEVICE), y.to(DEVICE)
            _reset()
            t0 = time.perf_counter()
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            ms = (time.perf_counter() - t0) * 1000
            pk = _peak()
            peaks.append(pk); times.append(ms)
            curve.append({"step": i, "peak_mb": pk, "ms": ms})
            _clear()
        status = "ok"
        err = None
    except torch.cuda.OutOfMemoryError as e:
        status = "oom"; err = str(e)
    except Exception as e:
        status = "error"; err = str(e); traceback.print_exc()

    del model, opt, crit; _clear()
    return {
        "status": status, "error": err,
        "peak_mb": max(peaks) if peaks else 0,
        "avg_ms":  sum(times)/len(times) if times else 0,
        "curve": curve,
        "param_mb": 0,  # filled by caller
    }


# ═══════════════════════════════════════════════════════════════════════════
# V6 Full Activation Offload
# ═══════════════════════════════════════════════════════════════════════════
def run_v6(model, bs, seq_len, num_steps):
    model = model.to(DEVICE)
    # foreach=False 避免多张量合并操作导致显存碎片（大模型关键）
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, foreach=False)
    crit = nn.CrossEntropyLoss()
    curve, peaks, times, off_list = [], [], [], []

    def _pack(t): return t.cpu()
    def _unpack(t): return t.to(DEVICE)

    try:
        model.train()
        for i in range(num_steps):
            x, y = make_batch(bs, seq_len)
            x, y = x.to(DEVICE), y.to(DEVICE)
            _reset()
            pack_bytes = [0]; pack_n = [0]

            def _pk(t):
                pack_bytes[0] += t.nbytes; pack_n[0] += 1
                return t.cpu()

            t0 = time.perf_counter()
            opt.zero_grad()
            with torch.autograd.graph.saved_tensors_hooks(_pk, _unpack):
                out = model(x)
            loss = crit(out, y)
            loss.backward()
            torch.cuda.empty_cache()   # 释放碎片，防止 optimizer step OOM
            opt.step()
            ms = (time.perf_counter() - t0) * 1000
            pk = _peak()
            off_mb = pack_bytes[0] / 1024**2
            peaks.append(pk); times.append(ms); off_list.append(off_mb)
            curve.append({"step": i, "peak_mb": pk, "ms": ms,
                          "off_mb": off_mb, "packs": pack_n[0]})
            _clear()
        status = "ok"; err = None
    except torch.cuda.OutOfMemoryError as e:
        status = "oom"; err = str(e)
    except Exception as e:
        status = "error"; err = str(e); traceback.print_exc()

    del model, opt, crit; _clear()
    return {
        "status": status, "error": err,
        "peak_mb":   max(peaks) if peaks else 0,
        "avg_ms":    sum(times)/len(times) if times else 0,
        "avg_off_mb": sum(off_list)/len(off_list) if off_list else 0,
        "curve": curve,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 单模型
# ═══════════════════════════════════════════════════════════════════════════
def run_one(name, cfg, skip_baseline=False):
    print(f"\n{'='*62}")
    print(f"  {name}  —  {cfg['desc']}")
    print(f"{'='*62}")
    bs, seq, ns = cfg["batch_size"], cfg["seq_len"], cfg["num_steps"]

    print(f"  加载模型 …", end=" ", flush=True)
    model = load_model(cfg["path"])
    param_mb = sum(p.nelement()*p.element_size() for p in model.parameters()) / 1024**2
    param_m  = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"参数 {param_m:.0f}M ({param_mb:.0f} MB)")
    del model; _clear()

    # baseline
    if skip_baseline:
        print(f"  [跳过 Baseline，直接跑 V6]")
        br = {"status": "skipped", "peak_mb": 0, "avg_ms": 0, "curve": [], "param_mb": param_mb}
    else:
        print(f"  [1/2] Baseline  bs={bs} …")
        _clear()
        m = load_model(cfg["path"])
        br = run_baseline(m, bs, seq, ns)
        br["param_mb"] = param_mb
        if br["status"] == "ok":
            print(f"        Peak={br['peak_mb']:.0f} MB   Avg step={br['avg_ms']:.1f} ms")
        else:
            print(f"        {br['status'].upper()}: {br['error'][:80]}")
        _clear()

    # v6
    print(f"  {'[2/2]' if not skip_baseline else '[1/1]'} V6 Offload  bs={bs} …")
    _clear()
    m = load_model(cfg["path"])
    vr = run_v6(m, bs, seq, ns)
    vr["param_mb"] = param_mb
    if vr["status"] == "ok":
        bpk = br.get("peak_mb", 0)
        save = (1 - vr["peak_mb"]/bpk)*100 if bpk else 0
        oh   = (vr["avg_ms"]/br["avg_ms"] - 1)*100 if br.get("avg_ms") else 0
        save_str = f"节省 {save:.0f}%" if bpk else "baseline已跳过"
        print(f"        Peak={vr['peak_mb']:.0f} MB ({save_str})  "
              f"Avg step={vr['avg_ms']:.1f} ms  "
              f"Offload={vr['avg_off_mb']:.0f} MB/step")
    else:
        print(f"        {vr['status'].upper()}: {vr['error'][:80]}")
    _clear()

    return {
        "name": name, "desc": cfg["desc"],
        "batch_size": bs, "seq_len": seq,
        "param_mb": param_mb, "param_m": param_m,
        "baseline": br, "v6": vr,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 画图
# ═══════════════════════════════════════════════════════════════════════════
def plot(all_res, out_dir):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  (matplotlib 不可用，跳过)"); return

    good = [(n, r) for n, r in all_res.items()
            if r["baseline"]["status"] == "ok" and r["v6"]["status"] == "ok"]
    if not good: return

    names  = [n for n, _ in good]
    b_peak = [r["baseline"]["peak_mb"] for _, r in good]
    v_peak = [r["v6"]["peak_mb"]       for _, r in good]
    b_ms   = [r["baseline"]["avg_ms"]  for _, r in good]
    v_ms   = [r["v6"]["avg_ms"]        for _, r in good]
    saves  = [(1 - vp/bp)*100 if bp else 0 for bp, vp in zip(b_peak, v_peak)]

    x = np.arange(len(names)); w = 0.35
    CB = "#4472C4"; CV = "#ED7D31"

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("V6 Activation Offloading — BERT & GPT Multi-Model\n(RTX 4060 8GB, seq_len=128)",
                 fontsize=12)

    # 显存柱
    ax = axes[0]
    b1 = ax.bar(x-w/2, b_peak, w, label="Baseline", color=CB, alpha=0.85)
    b2 = ax.bar(x+w/2, v_peak, w, label="V6 Offload", color=CV, alpha=0.85)
    for bar, v in zip(b1, b_peak): ax.text(bar.get_x()+bar.get_width()/2, v+30, f"{v:.0f}", ha="center", fontsize=7.5)
    for bar, v in zip(b2, v_peak): ax.text(bar.get_x()+bar.get_width()/2, v+30, f"{v:.0f}", ha="center", fontsize=7.5, color="darkred")
    ax.set_ylabel("Peak GPU Memory (MB)"); ax.set_title("Peak GPU Memory")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, fontsize=9)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    # 节省率
    ax = axes[1]
    bars = ax.bar(x, saves, color=CV, alpha=0.85)
    for bar, v in zip(bars, saves): ax.text(bar.get_x()+bar.get_width()/2, v+0.5, f"{v:.0f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Memory Savings (%)"); ax.set_title("Memory Savings vs Baseline")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, fontsize=9)
    ax.set_ylim(0, max(saves)*1.2 + 5); ax.grid(axis="y", alpha=0.3)

    # 步时
    ax = axes[2]
    b1 = ax.bar(x-w/2, b_ms, w, label="Baseline", color=CB, alpha=0.85)
    b2 = ax.bar(x+w/2, v_ms, w, label="V6 Offload", color=CV, alpha=0.85)
    for bar, v in zip(b1, b_ms): ax.text(bar.get_x()+bar.get_width()/2, v+1, f"{v:.0f}", ha="center", fontsize=7.5)
    for bar, v in zip(b2, v_ms): ax.text(bar.get_x()+bar.get_width()/2, v+1, f"{v:.0f}", ha="center", fontsize=7.5, color="darkred")
    ax.set_ylabel("Avg Step Time (ms)"); ax.set_title("Training Step Time")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, fontsize=9)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    p = os.path.join(out_dir, "hf_v6_comparison.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  主图 -> {p}")

    # 内存曲线
    for n, r in good:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6))
        fig.suptitle(f"{n} — {r['desc']}  (bs={r['batch_size']})", fontsize=11)
        bc = r["baseline"]["curve"]; vc = r["v6"]["curve"]
        a1.plot([c["step"] for c in bc], [c["peak_mb"] for c in bc], CB, lw=2, label="Baseline")
        a1.plot([c["step"] for c in vc], [c["peak_mb"] for c in vc], CV, lw=2, label="V6")
        a1.set_ylabel("Peak GPU Memory (MB)"); a1.legend(); a1.grid(alpha=0.3)
        a2.plot([c["step"] for c in bc], [c["ms"] for c in bc], CB, lw=2, label="Baseline")
        a2.plot([c["step"] for c in vc], [c["ms"] for c in vc], CV, lw=2, label="V6")
        a2.set_xlabel("Step"); a2.set_ylabel("Step Time (ms)"); a2.legend(); a2.grid(alpha=0.3)
        plt.tight_layout()
        cp = os.path.join(out_dir, f"curve_{n}.png")
        plt.savefig(cp, dpi=150, bbox_inches="tight")
        plt.close()
    print(f"  各模型曲线已保存至 {out_dir}")


# ═══════════════════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--v6-only", action="store_true", help="跳过 baseline，只跑 V6（用于大模型避免显存碎片）")
    args = parser.parse_args()

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}  {p.total_memory/1024**3:.1f} GB")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(PROJECT_ROOT, "experiments", "results", f"hf_v6_{ts}")
    os.makedirs(out, exist_ok=True)
    print(f"输出目录: {out}")

    models = {args.model: MODEL_CONFIGS[args.model]} if args.model else MODEL_CONFIGS

    all_res = {}
    for name, cfg in models.items():
        try:
            r = run_one(name, cfg, skip_baseline=args.v6_only)
            all_res[name] = r
            with open(os.path.join(out, f"{name}.json"), "w") as f:
                json.dump(r, f, indent=2, default=str)
        except Exception as e:
            print(f"! {name} 出错: {e}"); traceback.print_exc()
            all_res[name] = {"name": name, "error": str(e), "baseline": {}, "v6": {}}

    with open(os.path.join(out, "all.json"), "w") as f:
        json.dump(all_res, f, indent=2, default=str)

    if not args.no_plot:
        print("\n生成图表 …")
        try: plot(all_res, out)
        except Exception as e: print(f"  图表失败: {e}")

    # 汇总表
    print(f"\n{'='*78}")
    print("  V6 HuggingFace 多模型汇总")
    print(f"{'='*78}")
    print(f"  {'模型':<14} {'参数':>6} {'BS':>4}  {'B峰值':>7} {'V6峰值':>7} {'节省':>6}  {'B步时':>7} {'V6步时':>8} {'开销':>7}")
    print(f"  {'-'*76}")
    for name, r in all_res.items():
        b = r.get("baseline", {}); v = r.get("v6", {})
        if not b or not v: print(f"  {name:<14} ERROR"); continue
        pm  = f"{r.get('param_m',0):.0f}M"
        bs  = str(r.get("batch_size","?"))
        bp  = b.get("peak_mb",0);  vp = v.get("peak_mb",0)
        bms = b.get("avg_ms",0);   vms = v.get("avg_ms",0)
        bst = b.get("status","");  vst = v.get("status","")
        bp_s  = f"{bp:.0f}MB"  if bst=="ok" else bst.upper()
        vp_s  = f"{vp:.0f}MB"  if vst=="ok" else vst.upper()
        sav   = f"{(1-vp/bp)*100:.0f}%" if bst=="ok" and vst=="ok" and bp else "-"
        bms_s = f"{bms:.0f}ms" if bst=="ok" else "-"
        vms_s = f"{vms:.0f}ms" if vst=="ok" else "-"
        oh    = f"+{(vms/bms-1)*100:.0f}%" if bst=="ok" and vst=="ok" and bms else "-"
        print(f"  {name:<14} {pm:>6} {bs:>4}  {bp_s:>7} {vp_s:>7} {sav:>6}  {bms_s:>7} {vms_s:>8} {oh:>7}")
    print(f"\n结果目录: {out}")


if __name__ == "__main__":
    main()
