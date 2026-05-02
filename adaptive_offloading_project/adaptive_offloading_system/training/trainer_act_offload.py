"""
Activation Offload Trainer
===========================

Strategy: keep all model parameters on GPU at all times; offload forward-pass
intermediate activations (saved tensors) to CPU, reloading them just-in-time
during backward.

Mechanism: torch.autograd.graph.saved_tensors_hooks
  - pack_hook  : called when an intermediate tensor is saved for backward → move to CPU
  - unpack_hook: called when backward needs the tensor → move back to GPU

Constraint: PyTorch's fused SDPA kernels (FlashAttention, mem-efficient attn)
store backward tensors in a format incompatible with saved_tensors_hooks and
cause a segfault.  We therefore force the math (unfused) SDPA backend here.
This trades attention speed for activation-memory savings — acceptable when the
goal is fitting a larger batch/model into a fixed GPU budget.

Compared with V5 (param offload):
  - No per-layer fetch/offload of weights
  - No per-layer optimizer step
  - Standard optimizer.step() over all params
  - PCIe traffic = activation tensors (4–5 GB for 12L @bs48) instead of
    weights+opt-states (~4 GB for 12L)
  - Much simpler code; no layer-selection policy needed
"""

import time
import torch
import torch.nn as nn
from typing import Optional


class ActOffloadTrainer:
    """
    Trains a model with activation offloading via saved_tensors_hooks.

    Parameters
    ----------
    model       : nn.Module — must already be on `device` or will be moved
    optimizer   : torch.optim.Optimizer
    criterion   : loss function (input, target) -> scalar tensor
    device      : target device, default 'cuda'
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str = 'cuda',
    ):
        # ── Disable SDPA fused kernels (required for hook compatibility) ──
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion

        # Running statistics (reset each step)
        self._last_pack_count = 0
        self._last_offloaded_mb = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_step(self, inputs: torch.Tensor, labels: torch.Tensor) -> dict:
        """
        Perform one forward-backward-optimizer step with activation offloading.

        Returns dict with keys:
          loss           : float
          gpu_current_mb : GPU memory allocated after optimizer.step (MB)
          peak_fwd_mb    : GPU peak during forward (MB)
          offloaded_mb   : total bytes offloaded to CPU during this step (MB)
          pack_count     : number of tensors sent to CPU
          step_ms        : total wall-clock time for this step (ms)
        """
        inputs = inputs.to(self.device)
        labels = labels.to(self.device)

        self.model.train()
        self.optimizer.zero_grad()

        pack_count = [0]
        offloaded_bytes = [0]

        def _pack(t: torch.Tensor) -> torch.Tensor:
            pack_count[0] += 1
            offloaded_bytes[0] += t.nbytes
            return t.cpu()

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t.to(self.device)

        t0 = time.perf_counter()

        # Reset peak memory tracker for forward measurement
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()

        peak_fwd_mb = (
            torch.cuda.max_memory_allocated(self.device) / 1024 ** 2
            if torch.cuda.is_available() else 0.0
        )

        self.optimizer.step()

        step_ms = (time.perf_counter() - t0) * 1000.0
        gpu_mb = (
            torch.cuda.memory_allocated(self.device) / 1024 ** 2
            if torch.cuda.is_available() else 0.0
        )

        self._last_pack_count = pack_count[0]
        self._last_offloaded_mb = offloaded_bytes[0] / 1024 ** 2

        return {
            'loss': loss.item(),
            'gpu_current_mb': gpu_mb,
            'peak_fwd_mb': peak_fwd_mb,
            'offloaded_mb': self._last_offloaded_mb,
            'pack_count': pack_count[0],
            'step_ms': step_ms,
        }


def create_act_offload_trainer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str = 'cuda',
) -> ActOffloadTrainer:
    """Factory function matching the style of create_adaptive_trainer_v5."""
    return ActOffloadTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )
