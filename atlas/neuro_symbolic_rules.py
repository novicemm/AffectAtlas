import torch
import torch.nn as nn

from .frozen_atlas import AUS, EXPRESSIONS


def NOT(x):
    return 1 - x


def AND(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = out * x
    return out


def OR(x, y):
    return x + y - x * y


def IMPLY(x, y):
    return 1 - x + x * y


class NeuroSymbolicRules(nn.Module):
    def __init__(self, alpha=5.0, beta=5.0, w_exp_au_single=1.0, w_exp_au_pair=0.4, w_au_exp=0.4, w_au_exp_disgust=0.12,
                 w_au_exp_neutral=0.1, w_exp_va=0.5, w_au_va=0.2):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.w_single, self.w_pair, self.w_au_exp = w_exp_au_single, w_exp_au_pair, w_au_exp
        self.w_disgust, self.w_neutral, self.w_exp_va, self.w_au_va = w_au_exp_disgust, w_au_exp_neutral, w_exp_va, w_au_va

    def rules(self, e, au, va):
        E = {n: e[:, i] for i, n in enumerate(EXPRESSIONS)}
        U = {int(n[2:]): au[:, i] for i, n in enumerate(AUS)}
        v, a = va[:, 0], va[:, 1]
        P = {"PosV": torch.sigmoid(self.alpha * v), "NegV": torch.sigmoid(-self.alpha * v),
             "HighA": torch.sigmoid(self.beta * a), "LowA": torch.sigmoid(-self.beta * a),
             "NeuV": 1 - v.abs().clamp(max=1)}
        P["not LowA"] = NOT(P["LowA"])
        out = []

        def add(group, name, weight, x, y):
            out.append((group, name, weight, IMPLY(x, y)))

        # Table 8: EXP -> AU (34)
        singles = {"Happy": (12, 6), "Anger": (4, 5, 7, 23), "Sad": (1, 4, 15, 17), "Disgust": (9, 10),
                   "Surprise": (1, 2, 5, 26), "Fear": (1, 2, 4, 5, 20)}
        for k, ids in singles.items():
            for i in ids:
                add("exp_au", f"{k} -> AU{i}", self.w_single, E[k], U[i])
        tense = AND(OR(U[4], U[7]), OR(U[23], U[24]))
        sad = AND(U[1], OR(U[15], U[17]))
        for k, name, y in [
            ("Happy", "AU6 & AU12", AND(U[6], U[12])),
            ("Anger", "AU4 & AU7", AND(U[4], U[7])),
            ("Anger", "(AU4 | AU7) & (AU23 | AU24)", tense),
            ("Sad", "AU1 & (AU15 | AU17)", sad),
            ("Surprise", "AU1 & AU2", AND(U[1], U[2])),
            ("Surprise", "AU5 & AU26", AND(U[5], U[26])),
            ("Surprise", "(AU1 | AU2) & AU5", AND(OR(U[1], U[2]), U[5])),
            ("Fear", "AU1 & AU2", AND(U[1], U[2])),
            ("Fear", "AU1 & AU5", AND(U[1], U[5])),
            ("Neutral", "not AU4", NOT(U[4])),
            ("Neutral", "not AU9", NOT(U[9])),
            ("Neutral", "not AU10", NOT(U[10])),
            ("Neutral", "not AU12", NOT(U[12])),
        ]:
            add("exp_au", f"{k} -> {name}", self.w_pair, E[k], y)
    
        act = torch.stack([U[i] for i in U if i not in (25, 26)]).mean(0)
        for name, x, k, w in [
            ("AU6 & AU12", AND(U[6], U[12]), "Happy", self.w_au_exp),
            ("AU4 & AU7", AND(U[4], U[7]), "Anger", self.w_au_exp),
            ("(AU4 | AU7) & (AU23 | AU24)", tense, "Anger", self.w_au_exp),
            ("AU1 & (AU15 | AU17)", sad, "Sad", self.w_au_exp),
            ("AU1 & AU2 & AU5", AND(U[1], U[2], U[5]), "Surprise", self.w_au_exp),
            ("AU5 & AU26", AND(U[5], U[26]), "Surprise", self.w_au_exp),
            ("AU1 & AU2 & AU4", AND(U[1], U[2], U[4]), "Fear", self.w_au_exp),
            ("AU9 | AU10", OR(U[9], U[10]), "Disgust", self.w_disgust),
            ("not Act", NOT(act), "Neutral", self.w_neutral),
        ]:
            add("au_exp", f"{name} -> {k}", w, x, E[k])

        for k, preds in {"Happy": ("PosV", "not LowA"), "Sad": ("NegV", "LowA"), "Anger": ("NegV", "HighA"),
                         "Disgust": ("NegV", "not LowA"), "Fear": ("NegV", "HighA"), "Neutral": ("NeuV", "LowA"),
                         "Surprise": ("HighA",)}.items():
            for p in preds:
                add("exp_va", f"{k} -> {p}", self.w_exp_va, E[k], P[p])
        
        for p, ids in {"PosV": (12, 6), "NegV": (4, 15, 9, 10, 23, 24), "HighA": (5, 7, 20, 26), "LowA": (15,)}.items():
            for i in ids:
                add("au_va", f"AU{i} -> {p}", self.w_au_va, U[i], P[p])
        return out

    def forward(self, e, au, va):
        rules = self.rules(e, au, va)
        s = torch.stack([r[3] for r in rules], 1)
        w = s.new_tensor([r[2] for r in rules])
        return ((1 - s) @ w).mean(), s.mean().detach()
