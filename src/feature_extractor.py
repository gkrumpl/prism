"""Minimal forward-hook feature extractor for ResNet backbones.

PRISM reads the four ResNet stage outputs (``layer1`` .. ``layer4``) and reduces
each one to a vector with global average pooling. That is all this module does:
one forward hook per stage, ``mean(dim=(2, 3))`` inside the hook.
"""

import torch
import torch.nn as nn

RESNET_LAYERS = ("layer1", "layer2", "layer3", "layer4")


class FeatureExtractor(nn.Module):
    """Wraps a network and returns ``(logits, {layer_name: (B, C) feature})``.

    Args:
        net: a ResNet-like backbone whose ``named_modules()`` contains ``layers``.
        layers: module names to hook. Defaults to the four ResNet stages.
    """

    def __init__(self, net: nn.Module, layers=RESNET_LAYERS):
        super().__init__()
        self.net = net
        self.layers = list(layers)
        self._feats = {}
        self._handles = []

        modules = dict(net.named_modules())
        missing = [name for name in self.layers if name not in modules]
        if missing:
            raise ValueError(
                f"Layers {missing} not found in the model. "
                f"PRISM expects a ResNet with modules {list(RESNET_LAYERS)}."
            )

        for name in self.layers:
            self._handles.append(modules[name].register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            # Global average pooling over the spatial dims: (B, C, H, W) -> (B, C).
            self._feats[name] = output.detach().mean(dim=(2, 3))

        return hook

    def forward(self, x):
        self._feats.clear()
        logits = self.net(x)
        feats = self._feats.copy()
        self._feats.clear()
        return logits, feats

    def remove_hooks(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._feats.clear()
