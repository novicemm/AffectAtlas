"""Frozen offline atlas M: the six base mappings between EXP, AU and VA."""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPRESSIONS = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
AUS = ["AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10", "AU11", "AU12", "AU15", "AU17", "AU20", "AU23", "AU24",
       "AU25", "AU26"]
PRIORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "priors")


def _load(folder, name):
    with open(os.path.join(folder, name)) as f:
        return json.load(f)


def all_au_vectors(k=len(AUS)):
    """All 2^k binary AU vectors."""
    return ((torch.arange(2 ** k)[:, None] >> torch.arange(k)) & 1).double()


def moments(entry):
    """Mean and diagonal variance of a Gaussian mixture."""
    c = entry["components"]
    w = torch.tensor([x["weight"] for x in c], dtype=torch.float64)[:, None]
    m = torch.tensor([x["mean"] for x in c], dtype=torch.float64)
    s = torch.tensor([x["covariance"] for x in c], dtype=torch.float64)
    mu = (w * m).sum(0)
    return mu, (w * (s + m ** 2)).sum(0) - mu ** 2


class FrozenAtlas(nn.Module):
    def __init__(self, priors_dir=PRIORS):
        super().__init__()
        n_e, n_au = len(EXPRESSIONS), len(AUS)

        # p(e)
        prior = _load(priors_dir, "p_e.json")
        p_e = torch.tensor([prior[e] for e in EXPRESSIONS], dtype=torch.float64)
        self._buffer("log_p_e", (p_e / p_e.sum()).log())

        # p(au | e): pairwise MRF.
        mrf = _load(priors_dir, "mrf_p_au_given_e.json")
        theta = torch.tensor([[mrf[e]["theta"][a] for a in AUS] for e in EXPRESSIONS], dtype=torch.float64)
        J = torch.tensor([[[mrf[e]["J"][a][b] for b in AUS] for a in AUS] for e in EXPRESSIONS], dtype=torch.float64)
        J = 0.5 * (J + J.transpose(1, 2))  
        J = J * (1 - torch.eye(n_au, dtype=torch.float64))
        states = all_au_vectors(n_au)
        energy = states @ theta.T + 0.5 * torch.stack([((states @ j) * states).sum(1) for j in J], 1)  # [2^17, E]
        log_z = torch.logsumexp(energy, 0)
        self._buffer("theta", theta)
        self._buffer("J", J)
        self._buffer("log_z", log_z)
        self._buffer("p_au_given_e", (energy - log_z).exp().T @ states)  # exact marginals p(au_k = 1 | e), [E, 17]

        # p(va | e): GMM
        gmm = [_load(priors_dir, "va_given_e.json")[e]["components"] for e in EXPRESSIONS]
        c_max = max(len(c) for c in gmm)
        w, m, s = torch.zeros(n_e, c_max), torch.zeros(n_e, c_max, 2), torch.ones(n_e, c_max, 2)
        w, m, s = w.double(), m.double(), s.double()
        for i, comps in enumerate(gmm):
            for j, c in enumerate(comps):
                w[i, j] = c["weight"]
                m[i, j] = torch.tensor(c["mean"], dtype=torch.float64)
                s[i, j] = torch.tensor(c["covariance"], dtype=torch.float64)
        self._buffer("gmm_log_w", w.log())
        self._buffer("gmm_mean", m)
        self._buffer("gmm_var", s)
        self._buffer("mu_e", (w[..., None] * m).sum(1))  # E[va | e]

        # Product of experts.
        def precision(entry):
            mu, var = moments(entry)
            return 1 / var, mu / var

        expr, single, pair = (_load(priors_dir, f) for f in ("va_given_e.json", "va_given_au.json",
                                                             "va_given_au_pair.json"))
        ex = [precision(expr[e]) for e in EXPRESSIONS]
        self._buffer("poe_e", torch.stack([torch.stack(x) for x in ex]))  # [E, 2 (precision, information), 2]
        self._buffer("poe_au", torch.stack([torch.stack(precision(single[a])) for a in AUS]))  # [17, 2, 2]
        self.pairs = [tuple(k.split("_")) for k in pair]
        self._buffer("pair_i", torch.tensor([AUS.index(a) for a, _ in self.pairs]))
        self._buffer("pair_j", torch.tensor([AUS.index(b) for _, b in self.pairs]))
        self._buffer("poe_pair", torch.stack([torch.stack(precision(pair[k])) for k in pair]))  # [P, 2, 2]

    def _buffer(self, name, value):
        self.register_buffer(name, value, persistent=False) 

    # ---- EXP -----
    def e2au(self, e):
        """p(au_k = 1 | e), the marginals of the MRF. e: [B, 7] probabilities."""
        return (e.double() @ self.p_au_given_e).to(e.dtype)

    def e2va(self, e):
        """Mean of p(va | e)."""
        return (e.double() @ self.mu_e).to(e.dtype)

    # ---- AU ----- 
    def au2e_log(self, au):
        """log p(e | au), Bayes' rule with the normalised MRF. au: [B, 17] in [0, 1].

        For probabilities the energy is its expectation under independent AUs."""
        u = au.double()
        log_lik = u @ self.theta.T + 0.5 * torch.einsum("bi,eij,bj->be", u, self.J, u) - self.log_z
        return F.log_softmax(self.log_p_e + log_lik, dim=1).to(au.dtype)

    def au2va(self, au):
        """Mean of p(va | au) = sum_e p(e | au) p(va | e, au), with p(va | e, au) from the PoE."""
        u = au.double()
        experts = torch.einsum("bk,kcd->bcd", u, self.poe_au)
        experts = experts + torch.einsum("bp,pcd->bcd", u[:, self.pair_i] * u[:, self.pair_j], self.poe_pair)
        total = self.poe_e[None] + experts[:, None]  # [B, E, 2, 2]
        mean = total[:, :, 1] / total[:, :, 0]  # information / precision
        return (self.au2e_log(u).exp()[..., None] * mean).sum(1).to(au.dtype)

    # ---- VA -----
    def va2e_log(self, va):
        """log p(e | va), Bayes' rule with the GMMs."""
        d = va.double()[:, None, None] - self.gmm_mean
        log_n = -0.5 * (d ** 2 / self.gmm_var + self.gmm_var.log()).sum(-1) - math.log(2 * math.pi)
        log_lik = torch.logsumexp(self.gmm_log_w + log_n, dim=2)
        return F.log_softmax(self.log_p_e + log_lik, dim=1).to(va.dtype)

    def va2au(self, va):
        """p(au_k = 1 | va) = sum_e p(au_k = 1 | e) p(e | va)."""
        return (self.va2e_log(va.double()).exp() @ self.p_au_given_e).to(va.dtype)
