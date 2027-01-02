"""VA -> EXP: Bayes' rule with the GMMs p(va | e), corrected in logit space."""
import torch.nn as nn
from .residual_adapter import ResidualAdapter


class VAToExp(nn.Module):
    def __init__(self, atlas, hidden=32):
        super().__init__()
        self.atlas = [atlas] 
        self.adapter = ResidualAdapter(7, hidden, norm_input=False)

    def base(self, x):
        return self.atlas[0].va2e_log(x).clamp_min(-18.4)  

    def forward(self, x):
        """Returns (EXP logits [B, 7], hidden activation)."""
        return self.adapter(self.base(x))
