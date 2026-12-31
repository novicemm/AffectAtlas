import torch
import torch.nn as nn


class ResidualAdapter(nn.Module):
    def __init__(self, dim, hidden=32, norm_input=False):
        super().__init__()
        first = [nn.LayerNorm(dim), nn.Linear(dim, hidden)] if norm_input else [nn.Linear(dim, hidden), nn.LayerNorm(hidden)]
        self.net = nn.Sequential(*first, nn.GELU(), nn.Linear(hidden, dim))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[3].weight)

    def forward(self, base):
        hidden = self.net[2](self.net[1](self.net[0](base)))
        return base + self.net[3](hidden), hidden


def logit(p, eps=1e-6):
    p = p.clamp(eps, 1 - eps)
    return torch.log(p) - torch.log1p(-p)
