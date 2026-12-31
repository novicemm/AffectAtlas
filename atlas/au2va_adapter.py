"""AU -> VA: product of EXP, single-AU and AU-pair experts, corrected in VA space."""
import torch.nn as nn

from .residual_adapter import ResidualAdapter


class AUToVA(nn.Module):
    def __init__(self, atlas, hidden=16):
        super().__init__()
        self.atlas = [atlas]  # in a list: the frozen atlas is shared and not a sub-module
        self.adapter = ResidualAdapter(2, hidden, norm_input=False)

    def base(self, x):
        return self.atlas[0].au2va(x)

    def forward(self, x):
        """Returns (VA mean [B, 2], hidden activation)."""
        return self.adapter(self.base(x))
