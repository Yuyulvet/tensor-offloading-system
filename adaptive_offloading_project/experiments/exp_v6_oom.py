"""V6 OOM Boundary Experiment: Baseline vs V6 (adaptive activation offload).

Architecture: each phase (baseline / V6) runs in its own subprocess so that
CUDA WDDM state from Phase 1 cannot corrupt Phase 2.

  python experiments/exp_v6_oom.py            # orchestrator: spawns both subprocesses
  python experiments/exp_v6_oom.py --phase 1  # baseline-only worker
  python experiments/exp_v6_oom.py --phase 2  # V6-only worker
"""
import sys
import os
import json
import subprocess
import torch
import torch.nn as nn
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

BATCH_SIZES = [32, 48, 64, 96, 128, 192, 256, 320]
SEQ_LEN = 128
NUM_STEPS = 3
V6_MEM_LIMIT = 0.001   # forces hard_limit every step (all layers offloaded)


# ---------------------------------------------------------------------------
# Phase workers
# ---------------------------------------------------------------------------

def make_batch(bs, device):
    inp = torch.randint(0, 10000, (bs, SEQ_LEN))
    lbl = torch.randint(0, 2, (bs,))
    return inp.to(device), lbl.to(device)


def run_baseline(bs):
    from experiments.exp_convergence import set_seed, clear_gpu, SEED, LR
    from baseline_system.models.transformer import TransformerClassifier
    from experiments.exp_convergence import V5CustomWrapper
    set_seed(SEED)
    base = TransformerClassifier(vocab_size=10000, d_model=768, nhead=12,
                                  num_layers=12, num_classes=2,
                                  max_len=SEQ_LEN, dropout=0.1)
    model = V5CustomWrapper(base).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    model.train()
    peak_mb = 0.0
    status = 'success'
    try:
        for _ in range(NUM_STEPS):
            inp, lbl = make_batch(bs, 'cuda')
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad()
            loss = crit(model(inp), lbl)
            loss.backward()
            opt.step()
            peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1024**2)
    except RuntimeError as e:
        status = 'OOM' if 'out of memory' in str(e).lower() else 'error'
    except Exception:
        status = 'error'
    finally:
        try:
            del model, opt, crit
        except Exception:
            pass
        from experiments.exp_convergence import clear_gpu
        clear_gpu()
    return {'status': status, 'peak_mb': peak_mb}


def run_v6(bs):
    from experiments.exp_convergence import set_seed, clear_gpu, SEED, LR
    from baseline_system.models.transformer import TransformerClassifier
    from experiments.exp_convergence import V5CustomWrapper
    from adaptive_offloading_system.training import create_adaptive_act_offload_trainer
    set_seed(SEED)
    base = TransformerClassifier(vocab_size=10000, d_model=768, nhead=12,
                                  num_layers=12, num_classes=2,
                                  max_len=SEQ_LEN, dropout=0.1)
    model = V5CustomWrapper(base)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    trainer = create_adaptive_act_offload_trainer(
        model=model, optimizer=opt, criterion=crit,
        memory_limit_gb=V6_MEM_LIMIT,
        profile_steps=0,
        verbose=False,
    )
    model.train()
    peak_mb = 0.0
    status = 'success'
    try:
        for _ in range(NUM_STEPS):
            inp, lbl = make_batch(bs, 'cpu')
            torch.cuda.reset_peak_memory_stats()
            trainer.train_step(inp, lbl)
            peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1024**2)
    except RuntimeError as e:
        status = 'OOM' if 'out of memory' in str(e).lower() else 'error'
    except Exception:
        status = 'error'
    finally:
        try:
            del trainer, model, opt, crit
        except Exception:
            pass
        from experiments.exp_convergence import clear_gpu
        clear_gpu()
    return {'status': status, 'peak_mb': peak_mb}


# ---------------------------------------------------------------------------
# Phase entry points (run in worker subprocesses)
# ---------------------------------------------------------------------------

def phase1_worker():
    """Run all baseline batch sizes; emit one JSON line per batch size."""
    results = {}
    oom_seen = False
    for bs in BATCH_SIZES:
        if oom_seen:
            results[bs] = {'status': 'skipped', 'peak_mb': 0}
        else:
            r = run_baseline(bs)
            results[bs] = r
            if 'OOM' in r['status']:
                oom_seen = True
        # Flush immediately so orchestrator can stream progress
        sys.stdout.write(f"RESULT {bs} {json.dumps(results[bs])}\n")
        sys.stdout.flush()


def phase2_worker():
    """Run all V6 batch sizes; emit one JSON line per batch size."""
    results = {}
    oom_seen = False
    for bs in BATCH_SIZES:
        if oom_seen:
            results[bs] = {'status': 'skipped', 'peak_mb': 0}
        else:
            r = run_v6(bs)
            results[bs] = r
            if 'OOM' in r['status']:
                oom_seen = True
        sys.stdout.write(f"RESULT {bs} {json.dumps(results[bs])}\n")
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Orchestrator: spawns isolated subprocesses for each phase
# ---------------------------------------------------------------------------

def run_phase_subprocess(phase_id: int) -> dict:
    """Launch this script with --phase N; parse RESULT lines from stdout."""
    cmd = [sys.executable, os.path.abspath(__file__), '--phase', str(phase_id)]
    results = {}
    print(f"\n=== Phase {phase_id}: {'Baseline' if phase_id == 1 else 'V6'} "
          f"(subprocess) ===", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=PROJECT_ROOT,
    )
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith('RESULT '):
            parts = line.split(' ', 2)
            bs = int(parts[1])
            r = json.loads(parts[2])
            results[bs] = r
            label = 'Baseline' if phase_id == 1 else 'V6'
            print(f"  bs={bs:<5}  {r['status']:<8}  peak={r['peak_mb']:.0f}MB",
                  flush=True)
    proc.wait()
    if proc.returncode not in (0, None):
        # Print any stderr for debugging
        err = proc.stderr.read()
        if err.strip():
            print(f"  [Phase {phase_id} subprocess stderr]:\n{err[:800]}", flush=True)
    return results


def main():
    gi = torch.cuda.get_device_properties(0)
    print(f"GPU: {gi.name}, VRAM: {gi.total_memory/1024**3:.1f}GB")
    print(f"V6 mem_limit={V6_MEM_LIMIT}GB (forces all-layer offload), steps={NUM_STEPS}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(PROJECT_ROOT, "experiments", "results", f"v6_oom_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    baseline_results = run_phase_subprocess(1)
    v6_results = run_phase_subprocess(2)

    # Merge into combined dict
    results = {bs: {} for bs in BATCH_SIZES}
    for bs in BATCH_SIZES:
        results[bs]['baseline'] = baseline_results.get(bs, {'status': '?', 'peak_mb': 0})
        results[bs]['v6'] = v6_results.get(bs, {'status': '?', 'peak_mb': 0})

    jpath = os.path.join(out_dir, "v6_oom.json")
    with open(jpath, 'w') as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)

    print(f"\n{'='*60}")
    print("  OOM Boundary Summary")
    print(f"{'='*60}")
    print(f"  {'batch':>6}  {'Baseline':>10}  {'B_peak':>8}  {'V6':>10}  {'V6_peak':>8}")
    print("-" * 60)
    for bs in BATCH_SIZES:
        r = results[bs]
        b = r.get('baseline', {})
        v = r.get('v6', {})
        print(f"  {bs:>6}  {b.get('status','?'):>10}  {b.get('peak_mb',0):>6.0f}MB"
              f"  {v.get('status','?'):>10}  {v.get('peak_mb',0):>6.0f}MB")

    print(f"\nDone! Results: {out_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if '--phase' in sys.argv:
        idx = sys.argv.index('--phase')
        phase = int(sys.argv[idx + 1])
        if phase == 1:
            phase1_worker()
        elif phase == 2:
            phase2_worker()
        else:
            print(f"Unknown phase: {phase}", file=sys.stderr)
            sys.exit(1)
    else:
        main()
