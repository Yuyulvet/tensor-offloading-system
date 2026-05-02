"""
V6 Pressure Threshold Sensitivity
=====================================
问题：low/high 阈值如何影响"卸多少层" → 显存 / 速度 / 收敛？

设计：
  - 固定模型 (12L_768)，batch=48，memory_limit_gb=2.0（压力≈0.66，稳定在 benefit_cost 区）
  - 扫描 (low, high) 组合
  - 50 steps（观察稳定态即可，不需要完整收敛）

运行：python experiments/exp_v6_threshold.py
"""

import sys, os, time, json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch, torch.nn as nn
from experiments.exp_convergence import (
    create_model, make_infinite_loader, set_seed, clear_gpu, SEED, LR,
)

NUM_STEPS  = 60   # 10 profile + 50 real
MEM_LIMIT  = 2.0  # GB — pressure ≈ 0.66 for 12L model

MODEL_CFG = dict(num_layers=12, d_model=768, nhead=12, dim_feedforward=3072,
                 batch_size=48, seq_len=128, num_steps=NUM_STEPS,
                 description="Transformer 12L-768")

# (low_threshold, high_threshold) pairs
THRESHOLD_PAIRS = [
    (0.20, 0.60),
    (0.30, 0.70),
    (0.40, 0.85),   # default
    (0.50, 0.90),
    (0.60, 0.95),
    (0.70, 0.95),   # very conservative (only offload under extreme pressure)
]


def run_one(low, high):
    from adaptive_offloading_system.training import create_adaptive_act_offload_trainer

    loader = make_infinite_loader(MODEL_CFG)
    model  = create_model(MODEL_CFG)
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    crit   = nn.CrossEntropyLoss()

    trainer = create_adaptive_act_offload_trainer(
        model=model, optimizer=opt, criterion=crit,
        memory_limit_gb=MEM_LIMIT,
        low_pressure_threshold=low,
        high_pressure_threshold=high,
        profile_steps=10, verbose=False,
    )

    records = []
    model.train()
    try:
        for step, (inp, lbl) in enumerate(loader):
            if step >= NUM_STEPS: break
            r = trainer.train_step(inp, lbl)
            records.append({
                'step': step,
                'loss': r['loss'],
                'peak_fwd_mb': r['peak_fwd_mb'],
                'step_ms': r['step_ms'],
                'n_offload_layers': r['n_offload_layers'],
                'pressure': r['pressure'],
                'strategy': r['strategy'],
            })
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            print(f"    OOM")
    finally:
        try: del trainer, model, opt, crit
        except: pass
        clear_gpu()

    return records


def summarize(records):
    valid = [r for r in records if r['step_ms'] > 0]
    return {
        'final_loss':      records[-1]['loss'] if records else 0,
        'avg_peak_fwd_mb': sum(r['peak_fwd_mb'] for r in records) / len(records) if records else 0,
        'avg_step_ms':     sum(r['step_ms'] for r in valid) / len(valid) if valid else 0,
        'avg_n_offload':   sum(r['n_offload_layers'] for r in records) / len(records) if records else 0,
        'strategy_dist':   {s: sum(1 for r in records if r['strategy'] == s)
                            for s in ['profiling', 'no_pressure', 'benefit_cost', 'hard_limit']},
    }


def main():
    gi = torch.cuda.get_device_properties(0)
    print(f"\nGPU: {gi.name}, 总显存: {gi.total_memory/1024**3:.1f}GB")
    print(f"模型: {MODEL_CFG['description']}, batch={MODEL_CFG['batch_size']}, "
          f"mem_limit={MEM_LIMIT}GB, steps={NUM_STEPS}\n")

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(PROJECT_ROOT, "experiments", "results", f"v6_threshold_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    all_results = {}

    for low, high in THRESHOLD_PAIRS:
        key = f"low={low}_high={high}"
        print(f"  [{key}]  running...", flush=True)
        records = run_one(low, high)
        s = summarize(records)
        all_results[key] = {'summary': s, 'records': records}
        print(f"    final_loss={s['final_loss']:.4f}  "
              f"avg_peak={s['avg_peak_fwd_mb']:.0f}MB  "
              f"avg_step={s['avg_step_ms']:.0f}ms  "
              f"avg_offload={s['avg_n_offload']:.1f}/12  "
              f"strategies={s['strategy_dist']}")

    # Save
    jpath = os.path.join(out_dir, "v6_threshold.json")
    with open(jpath, 'w') as f:
        json.dump({k: v['summary'] for k, v in all_results.items()}, f, indent=2)

    # Plot
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        keys     = list(all_results.keys())
        peaks    = [all_results[k]['summary']['avg_peak_fwd_mb'] for k in keys]
        step_ms  = [all_results[k]['summary']['avg_step_ms'] for k in keys]
        losses   = [all_results[k]['summary']['final_loss'] for k in keys]
        n_off    = [all_results[k]['summary']['avg_n_offload'] for k in keys]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Threshold Sensitivity — 12L-768, mem_limit={MEM_LIMIT}GB, "
                     f"batch={MODEL_CFG['batch_size']}", fontsize=12)

        x = range(len(keys))
        short_keys = [f"({p[0]},{p[1]})" for p in THRESHOLD_PAIRS]

        for ax, vals, ylabel, title, color in [
            (axes[0,0], peaks,   'Avg Fwd Peak (MB)', 'Memory Savings',      '#FF5722'),
            (axes[0,1], step_ms, 'Avg Step (ms)',     'Speed Overhead',      '#2196F3'),
            (axes[1,0], losses,  'Final Loss',        'Convergence Quality', '#4CAF50'),
            (axes[1,1], n_off,   'Avg Offload Layers','Layers Offloaded',    '#9C27B0'),
        ]:
            ax.bar(x, vals, color=color, alpha=0.8)
            ax.set_xticks(x); ax.set_xticklabels(short_keys, rotation=30, ha='right')
            ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis='y', alpha=0.3)

        axes[1,0].set_ylim(bottom=0.65)
        axes[1,1].axhline(12, color='gray', linestyle='--', linewidth=1, label='all layers')
        axes[1,1].legend()

        plt.tight_layout()
        p = os.path.join(out_dir, "v6_threshold.png")
        plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
        print(f"\n  图表: {p}")
    except ImportError:
        pass

    # Summary table
    print(f"\n{'='*80}")
    print(f"  Threshold Sensitivity 汇总  (mem_limit={MEM_LIMIT}GB)")
    print(f"{'='*80}")
    print(f"  {'(low, high)':>18}  {'peak_fwd':>10}  {'step_ms':>9}  {'loss':>8}  {'offload_layers':>15}")
    print("-" * 80)
    for (low, high), key in zip(THRESHOLD_PAIRS, keys):
        s = all_results[key]['summary']
        print(f"  ({low:.2f}, {high:.2f}){' (default)' if (low,high)==(0.40,0.85) else '':>10}  "
              f"{s['avg_peak_fwd_mb']:>10.0f}  "
              f"{s['avg_step_ms']:>9.0f}  "
              f"{s['final_loss']:>8.4f}  "
              f"{s['avg_n_offload']:>12.1f}/12")

    print(f"\n完成！结果目录: {out_dir}")


if __name__ == "__main__":
    main()
