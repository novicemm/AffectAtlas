"""EXP -> AU: MRF marginals p(au_k = 1 | e), corrected in logit space."""
import torch.nn as nn

from .residual_adapter import ResidualAdapter, logit


class ExpToAU(nn.Module):
    def __init__(self, atlas, hidden=32):
        super().__init__()
        self.atlas = [atlas]  # in a list: the frozen atlas is shared and not a sub-module
        self.adapter = ResidualAdapter(17, hidden, norm_input=True)

    def base(self, x):
        return logit(self.atlas[0].e2au(x))

    def forward(self, x):
        """Returns (AU logits [B, 17], hidden activation)."""
        return self.adapter(self.base(x))
