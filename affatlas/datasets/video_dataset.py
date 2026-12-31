import json
import random
from pathlib import Path

import librosa
import numpy as np
import torch
from decord import VideoReader
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import Wav2Vec2FeatureExtractor

from affatlas.models.wav2vec import Wav2VecModel


class VideoDataset(Dataset):
    def __init__(
        self,
        num_past_frames,
        n_sample_frames,
        img_size=(512, 512),
        audio_margin=2,
        metadata_paths=None,
        wav2vec="facebook/wav2vec2-base-960h",
        start=None,
        end=None,
    ):
        super().__init__()
        self.num_past_frames = num_past_frames
        self.n_sample_frames = n_sample_frames
        self.img_size = img_size
        self.audio_margin = audio_margin
        self.wav2vec = wav2vec
        self.sample_rate = 16000
        self.audio_encoder = None  

        self.metadata = []
        for metadata_path in metadata_paths:
            for line in Path(metadata_path).read_text().splitlines():
                if not line.strip():
                    continue
                self.metadata.append(json.loads(line))
        self.metadata = self.metadata[start:end]
        self.length = len(self.metadata)

        self.pixel_transforms = transforms.Compose(
            [
                transforms.Resize(self.img_size[0], antialias=True),
                transforms.CenterCrop(self.img_size),
                transforms.Normalize([0.5], [0.5], inplace=True),
            ]
        )

    def _load_audio_encoder(self):
        if self.audio_encoder is None:
            self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.wav2vec)
            self.audio_encoder = Wav2VecModel.from_pretrained(self.wav2vec).eval()

    @staticmethod
    def _vocals_path(audio_emb_path: str) -> Path:
        # <root>/audio_emb/<stem>.pt -> <root>/vocals/<stem>-raw_(Vocals)_Kim_Vocal_2.wav
        p = Path(audio_emb_path)
        return p.parent.parent / "vocals" / f"{p.stem}-raw_(Vocals)_Kim_Vocal_2.wav"

    @torch.no_grad()
    def _compute_audio_emb(self, audio_emb_path: str, video_length: int) -> torch.Tensor:
        y, sr = librosa.load(self._vocals_path(audio_emb_path), sr=None)
        speech = librosa.resample(y, orig_sr=sr, target_sr=self.sample_rate)
        feature = np.squeeze(self.feature_extractor(speech, sampling_rate=self.sample_rate).input_values)
        feature = torch.from_numpy(feature).float().unsqueeze(0)
        out = self.audio_encoder(feature, seq_len=video_length, output_hidden_states=True)
        return torch.stack(out.hidden_states[1:], dim=1).squeeze(0).permute(1, 0, 2).contiguous()  # (T, 12, 768)

    def _align_by_frame_idx(self, emo_dict: dict, video_length: int) -> dict:
        """
        If stored tensors length T != video_length, but frame_idx exists, align into full length arrays.
        Missing frames -> zeros (emo) and -1 (expr).
        """
        if "frame_idx" not in emo_dict:
            return emo_dict

        frame_idx = emo_dict["frame_idx"]
        if not torch.is_tensor(frame_idx):
            frame_idx = torch.tensor(frame_idx)
        frame_idx = frame_idx.long().view(-1)

        out = dict(emo_dict)

        # align emo
        if "emo" in emo_dict and emo_dict["emo"] is not None:
            emo = emo_dict["emo"]
            if not torch.is_tensor(emo):
                emo = torch.tensor(emo)
            emo = emo.float()
            d = emo.shape[1]
            full_emo = torch.zeros((video_length, d), dtype=emo.dtype)
            valid = (frame_idx >= 0) & (frame_idx < video_length)
            full_emo[frame_idx[valid]] = emo[valid]
            out["emo"] = full_emo

        return out

    def get_batch(self, idx, drop_rate=0.05):
        video_info = self.metadata[idx]
        video_path = video_info["video"]
        face_emb_path = video_info["face_emb"]
        audio_emb_path = video_info["audio_emb"]

        video_reader = VideoReader(video_path)
        video_length = len(video_reader)

        assert video_length > self.n_sample_frames + self.num_past_frames + 2 * self.audio_margin

        start_idx = random.randint(
            self.num_past_frames,
            video_length - self.n_sample_frames - self.audio_margin - 1,
        )

        batch_idx = np.arange(start_idx, start_idx + self.n_sample_frames)
        pixel_values = torch.from_numpy(video_reader.get_batch(batch_idx).asnumpy()).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values / 255.0  # (F, C, H, W)

        ref_img_idx = random.randint(
            self.num_past_frames,
            video_length - self.n_sample_frames - self.audio_margin - 1,
        )
        pixel_values_ref_img = (
            torch.from_numpy(video_reader[ref_img_idx].asnumpy()).unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        )
        pixel_values_ref_img = pixel_values_ref_img / 255.0

        face_emb = torch.load(face_emb_path)  # (512)
        full_audio_emb = self._compute_audio_emb(audio_emb_path, video_length)  # (T, 12, 768)
        assert (
            full_audio_emb.shape[0] == video_length
        ), f"Audio embedding length {full_audio_emb.shape[0]} != video length {video_length}"

        indices = torch.arange(2 * self.audio_margin + 1) - self.audio_margin
        center_indices = torch.arange(start_idx, start_idx + self.n_sample_frames).unsqueeze(1) + indices.unsqueeze(0)
        audio_emb = full_audio_emb[center_indices]  # (F, 2*margin+1, 12, 768)

        if torch.rand(1).item() < drop_rate:
            for i in range(self.audio_margin):
                audio_emb[i, : self.audio_margin - i] = audio_emb[i, self.audio_margin - i]

        # Affect vectors of the AffectAtlas teacher, (F, 128)
        affect = self._align_by_frame_idx(torch.load(video_info["affect_emotion"]), video_length)["emo"].float()
        if affect.shape[0] != video_length:
            raise ValueError(f"affect length {affect.shape[0]} != video length {video_length}")
        emo = affect[start_idx : start_idx + self.n_sample_frames]

        
        label = torch.load(video_info["audio_emotion"])
        assert label.shape[0] == video_length, f"Label length {label.shape[0]} != video length {video_length}"
        label = torch.mode(label[start_idx : start_idx + self.n_sample_frames]).values.long()

        if self.num_past_frames > 0:
            motion_idx = np.arange(start_idx - self.num_past_frames, start_idx)
            pixel_values_motion = (
                torch.from_numpy(video_reader.get_batch(motion_idx).asnumpy()).permute(0, 3, 1, 2).contiguous()
            )
            pixel_values_motion = pixel_values_motion / 255.0

            if torch.rand(1).item() < drop_rate:
                pixel_values_motion = pixel_values[0].unsqueeze(0).repeat(self.num_past_frames, 1, 1, 1)

            pixel_values_ref_img = torch.cat([pixel_values_ref_img, pixel_values_motion], dim=0)

        del video_reader

        return pixel_values, pixel_values_ref_img, face_emb, audio_emb, emo, label

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        self._load_audio_encoder()  
        while True:
            try:
                pixel_values, pixel_values_ref_img, face_emb, audio_emb, emo, label = self.get_batch(idx)
                break
            except Exception as e:
                print(e)
                idx = random.randint(0, self.length - 1)

        pixel_values = self.pixel_transforms(pixel_values)
        pixel_values_ref_img = self.pixel_transforms(pixel_values_ref_img)

        return {
            "pixel_values": pixel_values,
            "pixel_values_ref_img": pixel_values_ref_img,
            "face_emb": face_emb,
            "audio_emb": audio_emb,
            "emo": emo,
            "label": label,
        }
