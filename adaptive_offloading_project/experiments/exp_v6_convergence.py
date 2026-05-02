"""
V6 Convergence Quality Comparison
=====================================
三方对比：Baseline  /  ActOffload（全量卸载）  /  V6-Adaptive（自适应卸载）

核心问题：自适应激活卸载是否影响每步梯度更新质量？
  - Loss vs Step：相同梯度步数下，三者收敛曲线是否一致？
  - Loss vs Time：实际时间效率如何？
  - V6 在 benefit_cost 区间（memory_limit_gb=2.5）只卸部分层，时间开销 < ActOffload

运行：python experiments/exp_v6_convergence.py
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

# V6 memory_limit_gb=2.5 → pressure = 1354/2560 = 0.53 → benefit_cost (partial offload)
V6_MEM_LIMIT = 2.5

MODEL_CONFIGS = {
    "vanilla_transformer": dict(
        num_layers=6, d_model=512, nhead=8, dim_feedforward=2048,
        batch_size=32, seq_len=128, num_steps=200,
        description="Vanilla Transformer (6L, d_model=512)",
        v6_mem_limit=0.5,  # pressure = 314/512 = 0.61 → benefit_cost
    ),
    "transformer_12l_768": dict(
        num_layers=12, d_model=768, nhead=12, dim_feedforward=3072,
        batch_size=48, seq_len=128, num_steps=200,
        description="Transformer 12L-768  [Baseline peak ≈5.7GB]",
        v6_mem_limit=2.5,  # pressure = 1354/2560 = 0.53 → benefit_cost
    ),
}


def run_baseline(mname, cfg):
    loader = make_infinite_loader(cfg)
    model  = create_model(cfg).cuda()
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    crit   = nn.CrossEntropyLoss()
    records = []
    wall_start = time.perf_counter()
    try:
        model.train()
        for step, (inp, lbl) in enumerate(loader):
            if step >= cfg['num_steps']: break
            inp, lbl = inp.cuda(), lbl.cuda()
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad()
            loss = crit(model(inp), lbl)
            loss.backward(); opt.step()
            records.append({'step': step, 'loss': loss.item(),
                            'elapsed_ms': (time.perf_counter()-wall_start)*1000,
                            'peak_fwd_mb': torch.cuda.max_memory_allocated()/1024**2})
            if (step+1) % 50 == 0:
                print(f"    Baseline step {step+1}/{cfg['num_steps']}  loss={loss.item():.4f}")
    except RuntimeError as e:
        if 'out of memory' in str(e).lower(): print(f"  Baseline OOM")
        else: raise
    finally:
        try: del model, opt, crit
        except: pass
        clear_gpu()
    return records


def run_act_offload(mname, cfg):
    from adaptive_offloading_system.training import create_act_offload_trainer
    loader = make_infinite_loader(cfg)
    model  = create_model(cfg)
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    crit   = nn.CrossEntropyLoss()
    trainer = create_act_offload_trainer(model=model, optimizer=opt, criterion=crit)
    records = []
    wall_start = time.perf_counter()
    try:
        model.train()
        for step, (inp, lbl) in enumerate(loader):
            if step >= cfg['num_steps']: break
            r = trainer.train_step(inp, lbl)
            records.append({'step': step, 'loss': r['loss'],
                            'elapsed_ms': (time.perf_counter()-wall_start)*1000,
                            'peak_fwd_mb': r['peak_fwd_mb'],
                            'offloaded_mb': r['offloaded_mb']})
            if (step+1) % 50 == 0:
                print(f"    ActOffload step {step+1}/{cfg['num_steps']}  loss={r['loss']:.4f}  "
                      f"offloaded={r['offloaded_mb']:.0f}MB")
    except Exception as e:
        print(f"  ActOffload error: {e}")
    finally:
        try: del trainer, model, opt, crit
        except: pass
        clear_gpu()
    return records


def run_v6(mname, cfg):
    from adaptive_offloading_system.training import create_adaptive_act_offload_trainer
    mem_limit = cfg.get('v6_mem_limit', 2.5)
    loader = make_infinite_loader(cfg)
    model  = create_model(cfg)
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    crit   = nn.CrossEntropyLoss()
    trainer = create_adaptive_act_offload_trainer(
        model=model, optimizer=opt, criterion=crit,
        memory_limit_gb=mem_limit, profile_steps=10, verbose=True,
    )
    records = []
    wall_start = time.perf_counter()
    try:
        model.train()
        for step, (inp, lbl) in enumerate(loader):
            if step >= cfg['num_steps']: break
            r = trainer.train_step(inp, lbl)
            records.append({'step': step, 'loss': r['loss'],
                            'elapsed_ms': (time.perf_counter()-wall_start)*1000,
                            'peak_fwd_mb': r['peak_fwd_mb'],
                            'offloaded_mb': r['offloaded_mb'],
                            'n_offload_layers': r['n_offload_layers'],
                            'pressure': r['pressure'],
                            'strategy': r['strategy']})
            if (step+1) % 50 == 0:
                n_total = cfg['num_layers']
                print(f"    V6 step {step+1}/{cfg['num_steps']}  loss={r['loss']:.4f}  "
                      f"offload={r['n_offload_layers']}/{n_total}  pressure={r['pressure']:.2f}  "
                      f"strategy={r['strategy']}")
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        try: del trainer, model, opt, crit
        except: pass
        clear_gpu()
    return records


def plot_three_way(mname, cfg, b_rec, a_rec, v_rec, out_dir):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    SMOOTH = 15
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"V6 Convergence Comparison — {mname}\n{cfg['description']}\n"
                 f"batch={cfg['batch_size']}, seq={cfg['seq_len']}, "
                 f"V6 mem_limit={cfg.get('v6_mem_limit')}GB", fontsize=11)

    SERIES = [('Baseline', b_rec, '#2196F3'),
              ('ActOffload', a_rec, '#FF9800'),
              ('V6-Adaptive', v_rec, '#FF5722')]

    for ax_idx, (ax, xlabel, xkey) in enumerate([
        (axes[0], 'Gradient Steps', 'step'),
        (axes[1], 'Wall-clock Time (s)', 'elapsed_ms'),
    ]):
        for label, records, color in SERIES:
            if not records: continue
            xs = [r[xkey] / (1000 if xkey == 'elapsed_ms' else 1) for r in records]
            ys = [r['loss'] for r in records]
            sm = smooth(ys, SMOOTH)
            ax.plot(xs, ys, alpha=0.15, color=color, linewidth=0.8)
            ax.plot(xs, sm, color=color, linewidth=2.0, label=label)
        ax.set_xlabel(xlabel); ax.set_ylabel('Cross-Entropy Loss')
        ax.set_title('Loss vs Steps' if xkey == 'step' else 'Loss vs Time')
        ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(bottom=0)

    # Forward peak memory per step
    ax3 = axes[2]
    for label, records, color in SERIES:
        if not records or 'peak_fwd_mb' not in records[0]: continue
        steps = [r['step'] for r in records]
        peaks = [r['peak_fwd_mb'] for r in records]
        ax3.plot(steps, peaks, color=color, linewidth=1.2, alpha=0.8, label=label)
    ax3.set_xlabel('Step'); ax3.set_ylabel('Forward Peak GPU (MB)')
    ax3.set_title('Forward Peak Memory per Step')
    ax3.legend(); ax3.grid(alpha=0.3); ax3.set_ylim(bottom=0)

    plt.tight_layout()
    p = os.path.join(out_dir, f"v6_convergence_{mname}.png")
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  图表: {p}")


def main():
    gi = torch.cuda.get_device_properties(0)
    print(f"\nGPU: {gi.name}, 总显存: {gi.total_memory/1024**3:.1f}GB")
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(PROJECT_ROOT, "experiments", "results", f"v6_convergence_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    all_results = {}

    for mname, cfg in MODEL_CONFIGS.items():
        print(f"\n{'='*65}\n  {mname}  —  {cfg['description']}\n{'='*65}")

        print(f"\n  [1/3] Baseline...")
        b_rec = run_baseline(mname, cfg)
        b_met = compute_metrics(b_rec)

        print(f"\n  [2/3] ActOffload (global)...")
        a_rec = run_act_offload(mname, cfg)
        a_met = compute_metrics(a_rec)

        print(f"\n  [3/3] V6 Adaptive (mem_limit={cfg.get('v6_mem_limit')}GB)...")
        v_rec = run_v6(mname, cfg)
        v_met = compute_metrics(v_rec)

        all_results[mname] = dict(baseline=b_rec, act_offload=a_rec, v6=v_rec,
                                   b_met=b_met, a_met=a_met, v_met=v_met)

        jpath = os.path.join(out_dir, f"v6_convergence_{mname}.json")
        with open(jpath, 'w') as f:
            json.dump({'baseline': b_rec, 'act_offload': a_rec, 'v6': v_rec,
                       'b_metrics': b_met, 'a_metrics': a_met, 'v_metrics': v_met},
                      f, indent=2)

        plot_three_way(mname, cfg, b_rec, a_rec, v_rec, out_dir)

        for label, met, rec in [('Baseline', b_met, b_rec),
                                  ('ActOffload', a_met, a_rec),
                                  ('V6-Adaptive', v_met, v_rec)]:
            avg_peak = sum(r['peak_fwd_mb'] for r in rec)/len(rec) if rec else 0
            print(f"  {label:<14}  final_loss={met.get('final_loss',0):.4f}  "
                  f"AUC={met.get('avg_loss_auc',0):.4f}  "
                  f"avg_peak={avg_peak:.0f}MB  "
                  f"time={met.get('total_time_s',0):.1f}s")

    print(f"\n完成！结果目录: {out_dir}")


if __name__ == "__main__":
    main()
