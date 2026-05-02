"""
Transformer structure detector — auto-detects HuggingFace-style model architecture
"""

import torch.nn as nn
from typing import Dict, Any, List, Optional


class TransformerStructureDetector:
    """Auto-detects HuggingFace-style transformer model structure."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._detect()

    def _detect(self):
        if hasattr(self.model, 'embed_tokens'):
            self.embed_attr = 'embed_tokens'
        elif hasattr(self.model, 'embed'):
            self.embed_attr = 'embed'
        elif hasattr(self.model, 'wte'):
            self.embed_attr = 'wte'
        else:
            self.embed_attr = None

        if hasattr(self.model, 'layers'):
            self.layers_attr = 'layers'
        elif hasattr(self.model, 'transformer_layers'):
            self.layers_attr = 'transformer_layers'
        elif hasattr(self.model, 'transformer_blocks'):
            self.layers_attr = 'transformer_blocks'
        elif hasattr(self.model, 'h'):
            self.layers_attr = 'h'
        else:
            self.layers_attr = None

        if hasattr(self.model, 'norm'):
            self.norm_attr = 'norm'
        elif hasattr(self.model, 'layer_norm'):
            self.norm_attr = 'layer_norm'
        else:
            self.norm_attr = None

        if hasattr(self.model, 'lm_head'):
            self.head_attr = 'lm_head'
        elif hasattr(self.model, 'head'):
            self.head_attr = 'head'
        elif hasattr(self.model, 'fc'):
            self.head_attr = 'fc'
        elif hasattr(self.model, 'classifier'):
            self.head_attr = 'classifier'
        else:
            self.head_attr = None

        if hasattr(self.model, 'pos_encoder'):
            self.pos_encoder_attr = 'pos_encoder'
        elif hasattr(self.model, 'position_embeddings'):
            self.pos_encoder_attr = 'position_embeddings'
        else:
            self.pos_encoder_attr = None

    def get_embed(self) -> Optional[nn.Module]:
        if self.embed_attr is None:
            return None
        return getattr(self.model, self.embed_attr)

    def get_layers(self) -> Optional[nn.ModuleList]:
        if self.layers_attr is None:
            return None
        return getattr(self.model, self.layers_attr)

    def get_norm(self) -> Optional[nn.Module]:
        if self.norm_attr is None:
            return None
        return getattr(self.model, self.norm_attr)

    def get_head(self) -> Optional[nn.Module]:
        if self.head_attr is None:
            return None
        return getattr(self.model, self.head_attr)

    def num_layers(self) -> int:
        layers = self.get_layers()
        return 0 if layers is None else len(layers)

    def get_layer_name(self, idx: int) -> str:
        if self.layers_attr is None:
            return f"layer_{idx}"
        return f"{self.layers_attr}.{idx}"

    def get_active_layer_names(self, num_active: int) -> List[str]:
        """Return names of layers that should reside on GPU: embed + first num_active layers + norm + head."""
        names = []
        if self.embed_attr is not None:
            names.append(self.embed_attr)
        if self.layers_attr is not None:
            for i in range(min(num_active, self.num_layers())):
                names.append(self.get_layer_name(i))
        if self.norm_attr is not None:
            names.append(self.norm_attr)
        if self.head_attr is not None:
            names.append(self.head_attr)
        return names

    def get_deep_layer_names(self, num_active: int) -> List[str]:
        """Return names of deep layers that should be offloaded to CPU."""
        names = []
        if self.layers_attr is not None and self.num_layers() > num_active:
            for i in range(num_active, self.num_layers()):
                names.append(self.get_layer_name(i))
        return names

    def summary(self) -> Dict[str, Any]:
        return {
            'embed': self.embed_attr,
            'layers': self.layers_attr,
            'norm': self.norm_attr,
            'head': self.head_attr,
            'num_layers': self.num_layers(),
        }
