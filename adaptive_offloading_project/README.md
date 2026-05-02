# Adaptive Activation Offloading System

Memory-efficient deep learning training via per-layer activation offloading to CPU, using PyTorch's `saved_tensors_hooks` mechanism.

**Target:** Single consumer-grade GPU (e.g. RTX 4060 8 GB). **Key result:** Up to 83% peak GPU memory reduction with identical convergence quality.

---

## System

### Core Trainer — `AdaptiveActOffloadTrainer`

Located at `adaptive_offloading_system/training/trainer_adaptive_v6.py`.

- All model parameters stay on GPU at all times.
- Forward pass iterates transformer layers individually; layers in the offload set have their intermediate activations moved to CPU via `saved_tensors_hooks`.
- Backward pass automatically reloads activations from CPU (unpack hook).
- Optimizer step runs entirely on GPU (standard `optimizer.step()`).
- Three-tier decision strategy:
  - **no_pressure** — memory well within budget, no offloading
  - **benefit_cost** — greedy per-layer selection by activation size (profiled)
  - **hard_limit** — offload all layers under extreme memory pressure

```python
from adaptive_offloading_system import (
    AdaptiveActOffloadTrainer,
    TransformerStructureDetector,
)

# Wrap your transformer model (see example below)
trainer = AdaptiveActOffloadTrainer(
    model=wrapped_model,
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-4),
    criterion=nn.CrossEntropyLoss(),
    memory_limit_gb=2.5,       # GPU memory budget
    low_pressure_threshold=0.40, # below this: no offloading
    high_pressure_threshold=0.85, # above this: hard_limit
    profile_steps=10,            # steps to profile per-layer activation sizes
    verbose=True,
)

model.train()
for inputs, labels in dataloader:
    result = trainer.train_step(inputs, labels)
    # result keys: loss, peak_fwd_mb, offloaded_mb, n_offload_layers,
    #             pressure, strategy, step_ms, ...
```

### Model Wrapper

The `AdaptiveActOffloadTrainer` requires the model to expose a `layers` attribute pointing to the `nn.ModuleList` of transformer layers. Use the wrapper class defined in `test_v6_bs.py`:

```python
class ModelWrapper(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.add_module('embedding', base.embedding)
        self.add_module('pos_encoder', base.pos_encoder)
        self.add_module('transformer_encoder', base.transformer_encoder)
        self.add_module('dropout', base.dropout)
        self.add_module('fc', base.fc)
        self.d_model = base.d_model
        self.embed_tokens = base.embedding
        self.wte = base.embedding
        self.layers = base.transformer_encoder.layers
        self.h = base.transformer_encoder.layers
        self.lm_head = base.fc
        self.head = base.fc
        self.classifier = base.fc

    def forward(self, x):
        import math
        x = self.embedding(x) * math.sqrt(self.d_model)
        pos_enc = getattr(self, 'pos_encoder', None)
        if pos_enc is not None:
            x = pos_enc(x)
        x = self.dropout(x)
        x = x.transpose(0, 1)
        x = self.transformer_encoder(x)
        x = x.transpose(0, 1)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.fc(x)
```

### Non-Adaptive Baseline — `ActOffloadTrainer`

Full-model activation offloading (no per-layer selection). Offloads all forward activations to CPU. Simpler API but no adaptive strategy.

```python
from adaptive_offloading_system import ActOffloadTrainer

trainer = ActOffloadTrainer(
    model=model,
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-4),
    criterion=nn.CrossEntropyLoss(),
)
```

---

## Project Structure

```
adaptive_offloading_project/
├── adaptive_offloading_system/
│   ├── __init__.py
│   └── training/
│       ├── __init__.py
│       ├── structure_detector.py     # HuggingFace model structure auto-detection
│       ├── trainer_act_offload.py    # Full-model activation offload trainer
│       └── trainer_adaptive_v6.py   # Adaptive per-layer activation offload trainer
├── baseline_system/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── transformer.py           # TransformerClassifier definition
│   └── data/
│       ├── __init__.py
│       └── dataset.py              # DummyDataset + create_dummy_dataloaders
└── experiments/
    ├── exp_v6_convergence.py        # Convergence quality: baseline vs act-offload vs adaptive
    ├── exp_v6_oom.py               # OOM boundary: baseline fails, V6 succeeds
    ├── exp_v6_tradeoff.py          # Memory-speed tradeoff across memory limits
    ├── exp_v6_threshold.py         # Threshold sensitivity analysis
    ├── exp_v6_multi_model.py       # Custom transformer: multi-model comparison
    ├── exp_hf_v6.py               # HuggingFace models: BERT, GPT-2, GPT-2-Medium
    ├── test_v6_bs.py               # Quick batch-size smoke test
    ├── combine_hf_results.py        # Merge HuggingFace experiment results
    └── results/                     # Experiment output (JSON + PNG)
```

---

## Experiments

All experiments run from the `adaptive_offloading_project/` directory.

```bash
# Convergence quality comparison (3 systems, 200 steps)
python experiments/exp_v6_convergence.py

# OOM boundary (baseline vs V6 across batch sizes 32–320)
python experiments/exp_v6_oom.py

# Memory-speed tradeoff (7 memory limit configurations)
python experiments/exp_v6_tradeoff.py

# Threshold sensitivity (6 threshold pairs at fixed pressure)
python experiments/exp_v6_threshold.py

# Multi-model comparison (custom 6L-512, 12L-768, DistilGPT-2, GPT-2)
python experiments/exp_v6_multi_model.py

# HuggingFace model comparison (BERT-base, GPT-2, GPT-2-Medium)
python experiments/exp_hf_v6.py

# Quick smoke test (single batch size)
python experiments/test_v6_bs.py 128
```

Results are saved to `experiments/results/<experiment_name>_<timestamp>/`.

---

## Requirements

```
torch >= 2.0
transformers >= 4.0          # for HuggingFace model experiments
matplotlib >= 3.0              # for plotting (optional)
numpy
```

Install with:

```bash
pip install torch transformers matplotlib numpy
```

---

## Key Design Notes

- **SDPA kernel incompatibility:** PyTorch's fused SDPA kernels (FlashAttention, memory-efficient attention) are incompatible with `saved_tensors_hooks` and cause segmentation faults. Both trainers automatically disable all fused SDPA kernels and fall back to standard math attention.
- **Profiler warm-up:** The first `profile_steps` steps run with measure-only hooks (no offloading) to record per-layer activation sizes. This data drives the greedy benefit-cost layer selection.
- **Optimizer on GPU:** Unlike ZeRO-Offload approaches, parameters and optimizer states never leave GPU. The optimizer step is identical to the baseline.
