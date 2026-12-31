import argparse
import glob
import os

import torch
import torch.nn.functional as F

from .dataset import read_clip
from .frozen_atlas import AUS, EXPRESSIONS, PRIORS
from .joint_adapter import JointAffectAdapter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--priors_dir", default=PRIORS)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    model = JointAffectAdapter(args.priors_dir)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"])
    model = model.to(args.device).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.labels_dir, "*.jsonl")))
    paths = paths[:args.limit] if args.limit else paths
    written = 0
    for path in paths:
        out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + ".pt")
        if os.path.exists(out):
            continue
        frame_idx, e, au, va = read_clip(path)
        if len(e) == 0:
            print(f"no valid labels: {path}")
            continue
        with torch.no_grad():
            token = model.token(F.one_hot(torch.from_numpy(e), len(EXPRESSIONS)).float().to(args.device),
                                torch.from_numpy(au).to(args.device), torch.from_numpy(va).to(args.device)).float().cpu()
        if not torch.isfinite(token).all():
            raise FloatingPointError(f"non-finite token: {path}")
        torch.save({"emo": token, "emo_dim": token.shape[1], "expr_idx": torch.from_numpy(e).to(torch.int16),
                    "frame_idx": torch.from_numpy(frame_idx), "training_au_ids": [int(a[2:]) for a in AUS],
                    "training_expr_order": EXPRESSIONS}, out)
        written += 1
    print(f"{written} of {len(paths)} clips written to {args.out_dir}")


if __name__ == "__main__":
    main()
