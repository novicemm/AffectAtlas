"""VA -> AU: sum over e of p(au | e) p(e | va), corrected in logit space."""
import torch.nn as nn

from .residual_adapter import ResidualAdapter, logit


class VAToAU(nn.Module):
    def __init__(self, atlas, hidden=32):
        super().__init__()
        self.atlas = [atlas] 
        self.adapter = ResidualAdapter(17, hidden, norm_input=False)

    def base(self, x):
        return logit(self.atlas[0].va2au(x))

    def forward(self, x):
        return self.adapter(self.base(x))
