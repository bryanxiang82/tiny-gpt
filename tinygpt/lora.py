"""LoRA: Low-Rank Adaptation (Hu et al., 2021), written out.

Fine-tuning changes a pretrained weight W (out x in) by some delta. LoRA bets
that the useful delta has low rank, and learns it as the product of two thin
matrices instead of a full matrix:

    y = W x + (alpha / r) * B (A x)        A: (r x in), B: (out x r), r << in, out

  - W is frozen. Only A and B train: for a 768 x 2304 layer at r = 8, that is
    24,576 numbers instead of 1.8 million (1.4%).
  - B starts at zero, so at step 0 the model is exactly the pretrained model.
  - alpha / r scales the update, so changing r doesn't change the step size.
  - After training, B A can be added into W ("merging"): inference is as fast
    as the original model. Or keep adapters separate and swap them per request,
    which is how one server can host many fine-tunes of one base model.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        # Same initialization as the paper and PEFT: A random, B zero.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.merged:
            return y
        # (..., in) @ (in, r) @ (r, out): two thin matmuls, never the full out x in delta.
        return y + (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    def delta(self) -> torch.Tensor:
        """The full update B A * scale, shaped like base.weight."""
        return (self.lora_B @ self.lora_A) * self.scale

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight += self.delta().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta().to(self.base.weight.dtype)
            self.merged = False


def apply_lora(model: nn.Module, targets: tuple[str, ...] = ("c_attn",), r: int = 8,
               alpha: float = 16.0, dropout: float = 0.0) -> nn.Module:
    """Freeze the model and wrap every nn.Linear whose name ends with a target.

    The original LoRA paper adapted only the attention projections; adapting
    the MLP too ("c_fc", "mlp.c_proj") adds capacity for bigger changes.
    """
    for p in model.parameters():
        p.requires_grad = False
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and full.endswith(targets):
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
    return model


def lora_layers(model: nn.Module) -> list[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def merge_lora(model: nn.Module) -> nn.Module:
    for layer in lora_layers(model):
        layer.merge()
    return model


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter weights: what you save and ship (kilobytes to megabytes)."""
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}


def trainable_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
