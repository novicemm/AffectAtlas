import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import load_streams
from .frozen_atlas import EXPRESSIONS, PRIORS
from .joint_adapter import JointAffectAdapter
from .neuro_symbolic_rules import NeuroSymbolicRules

SPACES = ("e", "au", "va")


def ccc(x, y, eps=1e-8):
    mx, my = x.mean(0), y.mean(0)
    cov = ((x - mx) * (y - my)).mean(0)
    return 2 * cov / (x.var(0, unbiased=False) + y.var(0, unbiased=False) + (mx - my) ** 2 + eps)


def space_loss(space, pred, target):
    if space == "e":
        return F.cross_entropy(pred, target)  
    if space == "au":
        return F.binary_cross_entropy_with_logits(pred, target)
    return 1 - ccc(pred, target).mean()


def losses(model, rules, state, source):
    align, cycle, refined = 0.0, 0.0, {source: state[source]}
    for target in SPACES:
        if target == source:
            continue
        pred = model.translate(source, target, state[source])
        align = align + space_loss(target, pred, state[target])
        refined[target] = model.to_state(target, pred)
        cycle = cycle + space_loss(source, model.translate(target, source, refined[target]), state[source])
    logic, _ = rules(refined["e"], refined["au"], refined["va"])
    return align, cycle, logic


@torch.no_grad()
def evaluate(model, data, batch=65536, adapted=True):
    atlas, out = model.atlas, {}
    base = {"e2au": atlas.e2au, "va2au": atlas.va2au, "au2e": atlas.au2e_log, "va2e": atlas.va2e_log,
            "e2va": atlas.e2va, "au2va": atlas.au2va}
    for name in base:
        s, t = name.split("2")
        x, y = data[s], data[t]
        pred = []
        for i in range(0, len(x), batch):
            if adapted:
                pred.append(model.to_state(t, model.translate(s, t, x[i:i + batch])))
            else:
                pred.append(base[name](x[i:i + batch]))
        pred = torch.cat(pred)
        if t == "va":
            c = ccc(pred, y)
            out[f"{name}_ccc_v"], out[f"{name}_ccc_a"] = c[0].item(), c[1].item()
        elif t == "e":
            hit = F.one_hot(pred.argmax(1), len(EXPRESSIONS)).float()
            tp = (hit * y).sum(0)
            out[f"{name}_acc"] = (tp.sum() / len(y)).item()
            out[f"{name}_f1"] = (2 * tp / (hit.sum(0) + y.sum(0)).clamp_min(1)).mean().item()
        else:
            hit = (pred >= 0.5).float()
            out[f"{name}_f1"] = (2 * (hit * y).sum(0) / (hit.sum(0) + y.sum(0)).clamp_min(1)).mean().item()
            out[f"{name}_bce"] = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), y).item()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels_dir", required=True, help="teacher streams, one JSONL file per training clip")
    p.add_argument("--cache", default=None, help="default: <out_dir>/streams.npz")
    p.add_argument("--priors_dir", default=PRIORS)
    p.add_argument("--out_dir", default="outputs/atlas")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lambda_align", type=float, default=1.0)
    p.add_argument("--lambda_cyc", type=float, default=1.0)
    p.add_argument("--lambda_logic", type=float, default=0.002)
    p.add_argument("--val_ratio", type=float, default=0.05, help="share of clips held out")
    p.add_argument("--limit_clips", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=0, help="stop early (test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    e, au, va, clip = load_streams(args.labels_dir, args.cache or os.path.join(args.out_dir, "streams.npz"),
                                   limit=args.limit_clips)
    n_clips = int(clip.max()) + 1
    held_out = np.random.RandomState(args.seed).permutation(n_clips)[:max(1, int(n_clips * args.val_ratio))]
    is_val = np.isin(clip, held_out)
    print(f"{n_clips} clips, {len(e)} frames ({is_val.sum()} held out)", flush=True)

    def to_device(mask):
        return {"e": torch.from_numpy(e[mask]).to(args.device), "au": torch.from_numpy(au[mask]).to(args.device),
                "va": torch.from_numpy(va[mask]).to(args.device)}

    def teacher_state(d, idx=slice(None)):
        return {"e": F.one_hot(d["e"][idx], len(EXPRESSIONS)).float(), "au": d["au"][idx].float(), "va": d["va"][idx]}

    train, val = to_device(~is_val), teacher_state(to_device(is_val))
    model = JointAffectAdapter(args.priors_dir).to(args.device)
    rules = NeuroSymbolicRules()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print("frozen atlas:", {k: round(v, 3) for k, v in evaluate(model, val, adapted=False).items()}, flush=True)

    n, best, step = len(train["e"]), float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        t0, order = time.time(), torch.randperm(n, device=args.device)
        total, count = torch.zeros(3, device=args.device), 0
        for i in range(0, n - args.batch_size + 1, args.batch_size):
            state = teacher_state(train, order[i:i + args.batch_size])
            align, cycle, logic = losses(model, rules, state, random.choice(SPACES))
            loss = args.lambda_align * align + args.lambda_cyc * cycle + args.lambda_logic * logic
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += torch.stack([align, cycle, logic]).detach()
            count += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break

        model.eval()
        with torch.no_grad():
            parts = []
            perm = torch.randperm(len(val["e"]), generator=torch.Generator().manual_seed(0)).to(args.device)
            for idx in perm.split(4096)[:50]:
                batch = {k: v[idx] for k, v in val.items()}
                parts += [torch.stack(losses(model, rules, batch, s)) for s in SPACES]
            weight = torch.tensor([args.lambda_align, args.lambda_cyc, args.lambda_logic], device=args.device)
            val_loss = (torch.stack(parts).mean(0) * weight).sum().item()
        metrics = evaluate(model, val)
        model.train()

        record = {"epoch": epoch, "step": step, "seconds": round(time.time() - t0, 1), "val_loss": val_loss,
                  **dict(zip(("align", "cycle", "logic"), (total / count).tolist())), **metrics}
        with open(os.path.join(args.out_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")
        print({k: round(v, 4) for k, v in record.items()}, flush=True)
        ckpt = {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}
        torch.save(ckpt, os.path.join(args.out_dir, "atlas_adapters_last.pt"))
        if val_loss < best:
            best = val_loss
            torch.save(ckpt, os.path.join(args.out_dir, "atlas_adapters_best.pt"))
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
