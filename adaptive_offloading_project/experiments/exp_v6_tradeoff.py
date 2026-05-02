"""
V6 Memory-Speed Tradeoff Curve
================================
问题：memory_limit_gb 如何控制"卸多少激活值" → 对应的显存/速度如何变化？

设计：
  - 固定模型 (12L_768)，batch_size=48，100 steps
  - 从 None（不卸）到 0.5GB（极限卸）扫描 memory_limit_gb
  - 每个配置记录：avg peak_fwd_mb / avg step_ms / final loss / avg n_offload_layers

参数压力分析（12L_768 @ bs=48，参数 1354MB）：
  None   → no offload (Baseline behavior)
  4.0 GB → pressure=0.33 → no_pressure
  3.0 GB → pressure=0.44 → benefit_cost
  2.5 GB → pressure=0.53 → benefit_cost
  2.0 GB → pressure=0.66 → benefit_cost
  1.5 GB → pressure=0.88 → hard_limit (ceil(12/3)=4 layers)
  1.0 GB → pressure=1.32 → hard_limit
  0.5 GB → pressure=2.64 → hard_limit

运行：python experiments/exp_v6_tradeoff.py
"""

import sys, os, time, json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch, torch.nn as nn
from experiments.exp_convergence import (
    create_model, make_infinite_loader, compute_metrics, smooth,
    set_seed, clear_gpu, SEED, LR,
)

NUM_STEPS    = 100
MODEL_NAME   = "transformer_12l_768"
MODEL_CFG    = dict(num_layers=12, d_model=768, nhead=12, dim_feedforward=3072,
                    batch_size=48, seq_len=128, num_steps=NUM_STEPS,
                    description="Transformer 12L-768")

# None = no limit (acts like Baseline but with SDPA disabled)
MEMORY_LIMITS = [None, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0]


def run_one(memory_limit_gb):
    from adaptive_offloading_system.training import create_adaptive_act_offload_trainer

    loader = make_infinite_loader(MODEL_CFG)
    model  = create_model(MODEL_CFG)
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    crit   = nn.CrossEntropyLoss()

    trainer = create_adaptive_act_offload_trainer(
        model=model, optimizer=opt, criterion=crit,
        memory_limit_gb=memory_limit_gb,
        profile_steps=10, verbose=False,
    )

    records = []
    model.train()
    try:
        for step, (inp, lbl) in enumerate(loader):
            if step >= NUM_STEPS:
                break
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
            print(f"    OOM!")
        else:
            raise
    finally:
        try: del trainer, model, opt, crit
        except: pass
        clear_gpu()

    return records


def summarize(records):
    if not records:
        return {}
    valid = [r for r in records if r['step_ms'] > 0]  # skip profiling steps
    return {
        'final_loss':         records[-1]['loss'],
        'avg_peak_fwd_mb':    sum(r['peak_fwd_mb'] for r in records) / len(records),
        'avg_step_ms':        sum(r['step_ms'] for r in valid) / len(valid) if valid else 0,
        'avg_n_offload':      sum(r['n_offload_layers'] for r in records) / len(records),
        'avg_pressure':       sum(r['pressure'] for r in records) / len(records),
    }


def main():
    gi = torch.cuda.get_device_properties(0)
    print(f"\nGPU: {gi.name}, 总显存: {gi.total_memory/1024**3:.1f}GB")
    print(f"模型: {MODEL_CFG['description']}, batch={MODEL_CFG['batch_size']}, steps={NUM_STEPS}\n")

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(PROJECT_ROOT, "experiments", "results", f"v6_tradeoff_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    all_results = {}

    for limit in MEMORY_LIMITS:
        label = f"{limit}GB" if limit else "None(NoLimit)"
        print(f"  [{label}]  running {NUM_STEPS} steps...", flush=True)
        records = run_one(limit)
        s = summarize(records)
        all_results[label] = {'records': records, 'summary': s}
        print(f"    final_loss={s.get('final_loss',0):.4f}  "
              f"avg_peak_fwd={s.get('avg_peak_fwd_mb',0):.0f}MB  "
              f"avg_step={s.get('avg_step_ms',0):.0f}ms  "
              f"avg_offload_layers={s.get('avg_n_offload',0):.1f}/12  "
              f"avg_pressure={s.get('avg_pressure',0):.2f}")

    # Save JSON
    jpath = os.path.join(out_dir, "v6_tradeoff.json")
    with open(jpath, 'w') as f:
        json.dump({k: {'summary': v['summary']} for k, v in all_results.items()},
                  f, indent=2)

    # Plot
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels   = list(all_results.keys())
        peaks    = [all_results[l]['summary'].get('avg_peak_fwd_mb', 0) for l in labels]
        step_ms  = [all_results[l]['summary'].get('avg_step_ms', 0) for l in labels]
        losses   = [all_results[l]['summary'].get('final_loss', 0) for l in labels]
        n_off    = [all_results[l]['summary'].get('avg_n_offload', 0) for l in labels]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle(f"V6 Memory-Speed Tradeoff — {MODEL_CFG['description']}\n"
                     f"batch={MODEL_CFG['batch_size']}, seq={MODEL_CFG['seq_len']}, "
                     f"steps={NUM_STEPS}", fontsize=11)

        x = range(len(labels))
        axes[0].bar(x, peaks, color='#FF5722', alpha=0.8)
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=30, ha='right')
        axes[0].set_ylabel('Avg Forward Peak GPU (MB)'); axes[0].set_title('Memory Savings')
        axes[0].axhline(peaks[0], color='gray', linestyle='--', linewidth=1, label='No limit')
        axes[0].legend(); axes[0].grid(axis='y', alpha=0.3)

        axes[1].bar(x, step_ms, color='#2196F3', alpha=0.8)
        axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=30, ha='right')
        axes[1].set_ylabel('Avg Step Time (ms)'); axes[1].set_title('Speed Overhead')
        axes[1].grid(axis='y', alpha=0.3)

        axes[2].bar(x, losses, color='#4CAF50', alpha=0.8)
        axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=30, ha='right')
        axes[2].set_ylabel('Final Loss'); axes[2].set_title('Convergence Quality')
        axes[2].set_ylim(bottom=0.65); axes[2].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        p = os.path.join(out_dir, "v6_tradeoff.png")
        plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
        print(f"\n  图表: {p}")
    except ImportError:
        pass

    # Summary table
    print(f"\n{'='*75}")
    print(f"  {'limit':>12}  {'peak_fwd':>10}  {'step_ms':>9}  {'final_loss':>11}  {'offload_layers':>14}")
    print("-" * 75)
    for label in labels:
        s = all_results[label]['summary']
        print(f"  {label:>12}  {s.get('avg_peak_fwd_mb',0):>10.0f}  "
              f"{s.get('avg_step_ms',0):>9.0f}  "
              f"{s.get('final_loss',0):>11.4f}  "
              f"{s.get('avg_n_offload',0):>14.1f}/12")

    print(f"\n完成！结果目录: {out_dir}")


if __name__ == "__main__":
    main()
