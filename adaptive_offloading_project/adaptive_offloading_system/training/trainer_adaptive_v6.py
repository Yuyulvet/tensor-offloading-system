"""
Adaptive Activation Offload Trainer 
==========================================

Activation size profiling: 
During the first `profile_steps` steps, use a measure-only hook to count the number of bytes of tensors saved at each layer. 
Afterwards, during decision-making, sort layers greedily according to benefit descending.

Hard constraints: 
must disable SDPA fusion kernels (Flash / memory-efficient), otherwise backward will trigger a segmentation fault. 
Fallback to math attention (standard O(N²) attention).
"""

import time
import math
import os
import psutil
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Set, Tuple, Any

from .structure_detector import TransformerStructureDetector


class AdaptiveActOffloadTrainer:
    """
    All parameters stay on GPU.  Forward loops transformer layers one by one;
    layers in the 'offload set' are wrapped in saved_tensors_hooks so their
    intermediate activations are stored on CPU and reloaded during backward.

    Parameters
    ----------
    model                  : nn.Module (already wrapped, e.g. V5CustomWrapper)
    optimizer              : torch.optim.Optimizer
    criterion              : loss function
    device                 : 'cuda' or 'cpu'
    memory_limit_gb        : GPU budget (GB).  pressure = gpu_used / limit.
                             If None, no offloading ever triggers.
    low_pressure_threshold : pressure below this → no offloading
    high_pressure_threshold: pressure above this → offload ALL layers
    profile_steps          : number of steps to profile per-layer activation sizes
    verbose                : print diagnostic info
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion,
        device: str = 'cuda',
        memory_limit_gb: Optional[float] = None,
        low_pressure_threshold: float = 0.40,
        high_pressure_threshold: float = 0.85,
        profile_steps: int = 10,
        verbose: bool = True,
    ):
        # ── Disable SDPA fused kernels (required — they segfault with hooks) ──
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.memory_limit_mb = memory_limit_gb * 1024.0 if memory_limit_gb else None
        self.low_threshold = low_pressure_threshold
        self.high_threshold = high_pressure_threshold
        self.profile_steps = profile_steps
        self.verbose = verbose

        # ── Detect transformer structure ──
        self._s = TransformerStructureDetector(model)
        self._layers = self._s.get_layers()          # nn.ModuleList or None
        self._n_layers = self._s.num_layers()

        # Determine if layers expect seq-first input (PyTorch default for
        # TransformerEncoderLayer unless batch_first=True)
        self._seq_first = False
        if self._layers and self._n_layers > 0:
            layer0 = self._layers[0]
            self._seq_first = not getattr(layer0, 'batch_first', False)

        # ── Per-layer activation size profile ──
        # _profile_bytes[i] accumulates saved-tensor bytes for layer i during profiling
        self._profile_bytes: List[List[int]] = [[] for _ in range(self._n_layers)]
        self._layer_act_sizes_mb: List[float] = [0.0] * self._n_layers
        self._profiling_done: bool = False

        self._step_count = 0

        # Handle profile_steps=0: skip profiling entirely, assume equal layer sizes
        if profile_steps == 0:
            self._profiling_done = True

        if verbose:
            print(f"  [AdaptiveActOffload] n_transformer_layers={self._n_layers}, "
                  f"seq_first={self._seq_first}, "
                  f"mem_limit={memory_limit_gb}GB, "
                  f"low={low_pressure_threshold:.0%}, "
                  f"high={high_pressure_threshold:.0%}, "
                  f"profile_steps={profile_steps}")

    # ------------------------------------------------------------------
    # Pressure & decision
    # ------------------------------------------------------------------

    def _get_pressure(self) -> float:
        if not torch.cuda.is_available() or self.memory_limit_mb is None:
            return 0.0
        return torch.cuda.memory_allocated() / 1024 ** 2 / self.memory_limit_mb

    def _decide(self) -> Tuple[Set[int], float, str]:
        """
        Returns (offload_layer_indices, pressure, strategy_name).

        strategy:
          'no_pressure'  — gpu well within limit, no offloading
          'benefit_cost' — partial offloading: greedy by activation size desc
          'hard_limit'   — offload all layers
        """
        pressure = self._get_pressure()

        if pressure < self.low_threshold or self._n_layers == 0:
            return set(), pressure, 'no_pressure'

        if pressure >= self.high_threshold:
            return set(range(self._n_layers)), pressure, 'hard_limit'

        # Partial: greedy by benefit (activation size) descending
        if self._profiling_done:
            sorted_idx = sorted(range(self._n_layers),
                                key=lambda i: self._layer_act_sizes_mb[i],
                                reverse=True)
        else:
            # Not profiled yet: offload first ceil(N/2) layers (rough fallback)
            n_half = math.ceil(self._n_layers / 2)
            return set(range(n_half)), pressure, 'benefit_cost'

        # Greedily pick layers until estimated GPU saving brings pressure < low_threshold
        target_save_mb = (pressure - self.low_threshold) * self.memory_limit_mb
        offload_set: Set[int] = set()
        saved_mb = 0.0
        for i in sorted_idx:
            if saved_mb >= target_save_mb:
                break
            offload_set.add(i)
            saved_mb += self._layer_act_sizes_mb[i]

        return offload_set, pressure, 'benefit_cost'

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _embed(self, inputs: torch.Tensor) -> torch.Tensor:
        """Embedding + pos_enc + dropout, returns tensor ready for transformer layers."""
        s = self._s
        embed = s.get_embed()
        if embed is not None:
            x = embed(inputs) * (embed.embedding_dim ** 0.5)
        else:
            x = inputs.float()

        if s.pos_encoder_attr:
            pe = getattr(self.model, s.pos_encoder_attr, None)
            if pe is not None:
                x = pe(x)

        _do = getattr(self.model, 'dropout', None)
        if isinstance(_do, nn.Dropout):
            x = _do(x)

        return x

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        """Pool + dropout + classification head."""
        if x.dim() == 3:
            x = x.mean(dim=1)

        _do = getattr(self.model, 'dropout', None)
        if isinstance(_do, nn.Dropout):
            x = _do(x)

        head = self._s.get_head()
        if head is not None:
            x = head(x)
        return x

    def _forward_with_offload(
        self, inputs: torch.Tensor, offload_set: Set[int]
    ) -> Tuple[torch.Tensor, float, int]:
        """
        Full forward pass: embed → per-layer (with optional hook) → head.

        Returns (outputs, offloaded_mb, pack_count).
        """
        pack_bytes = [0]
        pack_count = [0]

        def _pack(t: torch.Tensor) -> torch.Tensor:
            pack_bytes[0] += t.nbytes
            pack_count[0] += 1
            return t.cpu()

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t.to(self.device)

        x = self._embed(inputs)

        if self._seq_first:
            x = x.transpose(0, 1)

        if self._layers is not None:
            for i in range(self._n_layers):
                layer = self._layers[i]
                if i in offload_set:
                    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                        x = layer(x)
                else:
                    x = layer(x)

        if self._seq_first:
            x = x.transpose(0, 1)

        outputs = self._head(x)
        return outputs, pack_bytes[0] / 1024 ** 2, pack_count[0]

    # ------------------------------------------------------------------
    # Profiling  (measure-only during real training steps)
    # ------------------------------------------------------------------

    def _profile_train_step(
        self, inputs: torch.Tensor, labels: torch.Tensor
    ) -> float:
        """
        Run a full training step (forward + backward + optimizer) but with
        measure-only hooks instead of CPU offloading.  The hook records each
        layer's saved-tensor bytes and returns the tensor unchanged (stays on GPU),
        so backward works correctly.

        Must be called under torch.enable_grad() (i.e. normal training context).
        torch.no_grad() would prevent tensors from being saved for backward at all,
        making the hook invisible.
        """
        layer_bytes = [0] * self._n_layers
        current_layer = [-1]

        def _measure_pack(t: torch.Tensor) -> torch.Tensor:
            i = current_layer[0]
            if 0 <= i < self._n_layers:
                layer_bytes[i] += t.nbytes
            return t  # keep on GPU — no offload, just measure

        def _noop_unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        self.optimizer.zero_grad()

        x = self._embed(inputs)
        if self._seq_first:
            x = x.transpose(0, 1)

        if self._layers is not None:
            for i in range(self._n_layers):
                current_layer[0] = i
                with torch.autograd.graph.saved_tensors_hooks(_measure_pack, _noop_unpack):
                    x = self._layers[i](x)

        current_layer[0] = -1
        if self._seq_first:
            x = x.transpose(0, 1)

        outputs = self._head(x)
        loss = self.criterion(outputs, labels)
        loss.backward()
        self.optimizer.step()

        # Accumulate byte counts per layer for this step
        for i in range(self._n_layers):
            self._profile_bytes[i].append(layer_bytes[i])

        return loss.item()

    def _finalize_profile(self):
        """Compute per-layer average activation sizes from accumulated samples."""
        for i in range(self._n_layers):
            samples = self._profile_bytes[i]
            self._layer_act_sizes_mb[i] = (
                sum(samples) / len(samples) / 1024 ** 2 if samples else 0.0
            )
        self._profiling_done = True
        if self.verbose:
            total = sum(self._layer_act_sizes_mb)
            sizes_str = ', '.join(f'{v:.0f}' for v in self._layer_act_sizes_mb)
            print(f"  [AdaptiveActOffload] Profile done: "
                  f"total={total:.0f}MB/step, per_layer=[{sizes_str}]MB")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_step(self, inputs: torch.Tensor, labels: torch.Tensor) -> Dict[str, Any]:
        """
        One full training step with adaptive activation offloading.

        Return keys:
          loss, gpu_current_mb, peak_fwd_mb, offloaded_mb, pack_count,
          step_ms, n_offload_layers, n_keep_layers, pressure, strategy
        """
        inputs = inputs.to(self.device)
        labels = labels.to(self.device)
        self.model.train()

        # ── Activation size profiling (first profile_steps steps) ──
        if not self._profiling_done and self._step_count < self.profile_steps:
            loss_val = self._profile_train_step(inputs, labels)
            self._step_count += 1
            if self._step_count == self.profile_steps:
                self._finalize_profile()
            return {
                'loss': loss_val,
                'gpu_current_mb': torch.cuda.memory_allocated(self.device) / 1024 ** 2
                if torch.cuda.is_available() else 0.0,
                'peak_fwd_mb': 0.0,
                'offloaded_mb': 0.0,
                'pack_count': 0,
                'step_ms': 0.0,
                'n_offload_layers': 0,
                'n_keep_layers': self._n_layers,
                'pressure': self._get_pressure(),
                'strategy': 'profiling',
                'active_layers': self._n_layers,
                'total_time_ms': 0.0,
            }

        # ── Decide which layers to offload ──
        offload_set, pressure, strategy = self._decide()

        # ── Forward + backward + optimizer step ──
        self.optimizer.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        t0 = time.perf_counter()

        outputs, offloaded_mb, pack_count = self._forward_with_offload(inputs, offload_set)
        peak_fwd_mb = (
            torch.cuda.max_memory_allocated(self.device) / 1024 ** 2
            if torch.cuda.is_available() else 0.0
        )

        loss = self.criterion(outputs, labels)
        loss.backward()
        self.optimizer.step()

        step_ms = (time.perf_counter() - t0) * 1000.0

        self._step_count += 1
        gpu_mb = (
            torch.cuda.memory_allocated(self.device) / 1024 ** 2
            if torch.cuda.is_available() else 0.0
        )

        return {
            'loss': loss.item(),
            'gpu_current_mb': gpu_mb,
            'peak_fwd_mb': peak_fwd_mb,
            'offloaded_mb': offloaded_mb,
            'pack_count': pack_count,
            'step_ms': step_ms,
            'n_offload_layers': len(offload_set),
            'n_keep_layers': self._n_layers - len(offload_set),
            'pressure': pressure,
            'strategy': strategy,
            # V5-compatible keys
            'active_layers': self._n_layers - len(offload_set),
            'total_time_ms': step_ms,
        }


def create_adaptive_act_offload_trainer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion,
    device: str = 'cuda',
    memory_limit_gb: Optional[float] = None,
    **kwargs,
) -> AdaptiveActOffloadTrainer:
    """Factory function — mirrors create_adaptive_trainer_v5 signature."""
    return AdaptiveActOffloadTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        memory_limit_gb=memory_limit_gb,
        **kwargs,
    )
