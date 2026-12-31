"""Audio2Affect student: 3-layer MLP, Wav2Vec2 context window -> 128-D affect token per frame."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StudentConfig:
    student_type: str = "mlp"
    window_size: int = 5
    wav2vec_blocks: int = 12
    wav2vec_channels: int = 768
    output_dim: int = 128
    hidden_dim1: int = 512
    hidden_dim2: int = 256
    dropout: float = 0.1
    model_dim: int = 256
    num_layers: int = 2
    num_heads: int = 4
    feedforward_dim: int = 1024
    max_frames: int = 128


class MLPAudioAffectStudent(nn.Module):
    def __init__(self, cfg: StudentConfig):
        super().__init__()
        self.cfg = cfg
        din = cfg.window_size * cfg.wav2vec_blocks * cfg.wav2vec_channels
        self.fc1 = nn.Linear(din, cfg.hidden_dim1)
        self.fc2 = nn.Linear(cfg.hidden_dim1, cfg.hidden_dim2)
        self.fc3 = nn.Linear(cfg.hidden_dim2, cfg.output_dim)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(f"Expected (B,F,W,12,768), got {tuple(x.shape)}")
        b, f, w, l, c = x.shape
        exp = (self.cfg.window_size, self.cfg.wav2vec_blocks, self.cfg.wav2vec_channels)
        if (w, l, c) != exp:
            raise ValueError(f"Expected per-frame audio shape {exp}, got {(w,l,c)}")
        x = x.reshape(b, f, -1)
        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        return self.fc3(x)  # no final ReLU


def load_audio2affect(checkpoint_path, device, dtype=torch.float32):
    """Returns (model, checkpoint epoch)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = StudentConfig(**ckpt["model_config"])
    if cfg.student_type != "mlp":
        raise ValueError(f"Expected an MLP Audio2Affect checkpoint, got '{cfg.student_type}': {checkpoint_path}")
    model = MLPAudioAffectStudent(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.requires_grad_(False).eval().to(device=device, dtype=dtype)
    return model, ckpt.get("epoch")
