"""
Adaptive Activation Offloading System
===================================

Memory-efficient deep learning training via per-layer activation offloading
using PyTorch's saved_tensors_hooks mechanism.
"""

from .training import (
    TransformerStructureDetector,
    ActOffloadTrainer,
    create_act_offload_trainer,
    AdaptiveActOffloadTrainer,
    create_adaptive_act_offload_trainer,
)

__all__ = [
    "TransformerStructureDetector",
    "ActOffloadTrainer",
    "create_act_offload_trainer",
    "AdaptiveActOffloadTrainer",
    "create_adaptive_act_offload_trainer",
]
