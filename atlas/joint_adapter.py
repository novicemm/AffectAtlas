"""The adapted atlas: frozen atlas + the six residual adapters."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .au2e_adapter import AUToExp
from .au2va_adapter import AUToVA
from .e2au_adapter import ExpToAU
from .e2va_adapter import ExpToVA
from .frozen_atlas import PRIORS, FrozenAtlas
from .va2au_adapter import VAToAU
from .va2e_adapter import VAToExp


class JointAffectAdapter(nn.Module):
    """Spaces: "e" expression probabilities [B, 7], "au" AU probabilities [B, 17], "va" valence-arousal [B, 2]."""

    def __init__(self, priors_dir=PRIORS):
        super().__init__()
        self.atlas = FrozenAtlas(priors_dir)
        self.maps = nn.ModuleDict({
            "e2au": ExpToAU(self.atlas), "e2va": ExpToVA(self.atlas), "au2e": AUToExp(self.atlas),
            "au2va": AUToVA(self.atlas), "va2e": VAToExp(self.atlas), "va2au": VAToAU(self.atlas)})

    def translate(self, source, target, x):
        """T_{source -> target}(x) in the natural parameter space of the target (logits for e and au)."""
        return self.maps[f"{source}2{target}"](x)[0]

    @staticmethod
    def to_state(space, y):
        """Natural parameters"""
        return {"e": lambda: F.softmax(y, 1), "au": lambda: torch.sigmoid(y), "va": lambda: y}[space]()

    def token(self, e, au, va):
        """128-D affect token: hidden activations of AU->EXP | VA->EXP | EXP->AU | EXP->VA."""
        parts = [self.maps[n](x)[1] for n, x in (("au2e", au), ("va2e", va), ("e2au", e), ("e2va", e))]
        return torch.cat(parts, dim=1)
