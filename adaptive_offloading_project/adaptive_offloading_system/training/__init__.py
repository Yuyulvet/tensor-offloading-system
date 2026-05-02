"""
Adaptive Offloading System — Training Module
==========================================

This module provides PyTorch trainers for adaptive activation offloading
during transformer training on single consumer-grade GPUs.
"""

from .structure_detector import TransformerStructureDetector
from .trainer_act_offload import ActOffloadTrainer, create_act_offload_trainer
from .trainer_adaptive_v6 import AdaptiveActOffloadTrainer, create_adaptive_act_offload_trainer

__all__ = [
    "TransformerStructureDetector",
    "ActOffloadTrainer",
    "create_act_offload_trainer",
    "AdaptiveActOffloadTrainer",
    "create_adaptive_act_offload_trainer",
]
