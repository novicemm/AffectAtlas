"""AffectAtlas inference: reference image + driving audio -> emotion-aware talking-face video.

Wav2Vec2 -> Audio2Affect (3-layer MLP) -> affect tokens -> Diffusion UNet (emotion-aware audio-visual module).
A discrete emotion2vec label is also used in the emotion-adaptive normalization.
"""
import argparse
import logging
import os
import sys

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.utils.import_utils import is_xformers_available
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from packaging import version
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from affatlas.models.audio2affect import load_audio2affect
from affatlas.models.audio_proj import AudioProjModel
from affatlas.models.image_proj import ImageProjModel
from affatlas.models.unet_2d_condition import UNet2DConditionModel
from affatlas.models.unet_3d import UNet3DConditionModel
from affatlas.pipelines.video_pipeline import VideoPipeline
from affatlas.utils.audio_utils import extract_audio_emotion_labels, preprocess_audio, resample_audio
from affatlas.utils.vision_utils import preprocess_image, tensor_to_video


logger = logging.getLogger("AffectAtlas")
logger.setLevel(logging.INFO)


def parse_args():
    parser = argparse.ArgumentParser(description="Inference script for AffectAtlas")

    parser.add_argument("--config", type=str, default="configs/inference.yaml")
    parser.add_argument("--input_image", type=str)
    parser.add_argument("--input_audio", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--seed", type=int, default=None, help="Overrides seed in the config")

    return parser.parse_args()

def resolve_weights(source):
    """Local folder with the layout of the Hugging Face repository, or the repository id (downloaded once, then cached)."""
    if os.path.isdir(source):
        return source
    logger.info(f"Loading weights from https://huggingface.co/{source}")
    return snapshot_download(source, allow_patterns=["affect-atlas/*", "misc/*", "audio2affect_student.pt"])


def resolve_pairs(args, config):
    if args.input_image and args.input_audio:
        return [{"image": args.input_image, "audio": args.input_audio}]


    pairs_cfg = OmegaConf.select(config, "pairs")
    if pairs_cfg is not None:
        pairs = OmegaConf.to_container(pairs_cfg, resolve=True)
        if not isinstance(pairs, list):
            raise ValueError(f"config.pairs must be a list, got: {type(pairs)}")

        resolved = []
        for i, p in enumerate(pairs):
            if not isinstance(p, dict):
                raise ValueError(f"Bad config.pairs[{i}]. Expected dict. Got: {type(p)} -> {p}")
            img = p.get("image")
            aud = p.get("audio")
            if not img or not aud:
                raise ValueError(f"Bad config.pairs[{i}]. Expected keys: image, audio. Got: {p}")
            resolved.append({"image": img, "audio": aud})
        return resolved


    img = OmegaConf.select(config, "input_image")
    aud = OmegaConf.select(config, "input_audio")
    if img and aud:
        return [{"image": img, "audio": aud}]

    raise ValueError(
        "No input pairs found. Provide --input_image/--input_audio OR set config.pairs OR set config.input_image+config.input_audio."
    )
    
    
def main():
    args = parse_args()

    logger.info(f"Loading config from {args.config}")
    config = OmegaConf.load(args.config)

    output_dir = args.output_dir or OmegaConf.select(config, "output_dir")
    if not output_dir:
        raise ValueError("Missing output_dir. Provide --output_dir or set output_dir in the config yaml.")
    os.makedirs(output_dir, exist_ok=True)

    seed = args.seed if args.seed is not None else OmegaConf.select(config, "seed", default=42)
    generator = torch.manual_seed(seed)
    
    pairs = resolve_pairs(args, config)
    logger.info(f"Found {len(pairs)} (image,audio) pair(s)")

    weights = resolve_weights(config.weights)
    model_dir = os.path.join(weights, "affect-atlas")
    face_analysis = os.path.join(weights, "misc/face_analysis")
    vocal_separator = os.path.join(weights, "misc/vocal_separator/Kim_Vocal_2.onnx")
    student_path = os.path.join(weights, "audio2affect_student.pt")
    logger.info(f"Weights: {weights}")
    
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if config.weight_dtype == "fp16":
        weight_dtype = torch.float16
    elif config.weight_dtype == "bf16":
        weight_dtype = torch.bfloat16
    elif config.weight_dtype == "fp32":
        weight_dtype = torch.float32
    else:
        weight_dtype = torch.float32
    logger.info(f"Inference dtype: {weight_dtype}")

    
    logger.info("Loading models")
    vae = AutoencoderKL.from_pretrained(config.vae).to(device=device, dtype=weight_dtype)
    reference_net = UNet2DConditionModel.from_pretrained(
        model_dir, subfolder="reference_net", use_safetensors=True
    )
    diffusion_net = UNet3DConditionModel.from_pretrained(
        model_dir, subfolder="diffusion_net", use_safetensors=True
    )
    image_proj = ImageProjModel.from_pretrained(
        model_dir, subfolder="image_proj", use_safetensors=True
    )
    audio_proj = AudioProjModel.from_pretrained(
        model_dir, subfolder="audio_proj", use_safetensors=True
    )

    
    audio2affect, student_epoch = load_audio2affect(student_path, device=device)
    logger.info(f"Loaded Audio2Affect MLP from {student_path} (epoch={student_epoch})")

    vae.requires_grad_(False).eval()
    reference_net.requires_grad_(False).eval()
    diffusion_net.requires_grad_(False).eval()
    image_proj.requires_grad_(False).eval()
    audio_proj.requires_grad_(False).eval()

    
    if config.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers
            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.info(
                    "xFormers 0.0.16 may cause issues on some GPUs; upgrade if needed."
                )
            reference_net.enable_xformers_memory_efficient_attention()
            diffusion_net.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")


    noise_scheduler = FlowMatchEulerDiscreteScheduler()
    pipeline = VideoPipeline(
        vae=vae,
        reference_net=reference_net,
        diffusion_net=diffusion_net,
        scheduler=noise_scheduler,
        image_proj=image_proj,
    )
    pipeline.to(device=device, dtype=weight_dtype)

    img_size = (config.resolution, config.resolution)
    for idx, pair in enumerate(pairs):
        input_image_path = pair["image"]
        input_audio_path = pair["audio"]

        if "wav" not in input_audio_path:
            logger.warning(f"[{idx}] AffectAtlas might not generate full-length video for non-wav audio: {input_audio_path}")

        output_video_path = os.path.join(
            output_dir,
            f"{os.path.basename(input_image_path).split('.')[0]}_{os.path.basename(input_audio_path).split('.')[0]}.mp4",
        )

        if os.path.exists(output_video_path):
            logger.info(f"[{idx}] Output exists, skipping: {output_video_path}")
            continue

        logger.info(f"[{idx}] Processing image: {input_image_path}")
        pixel_values, face_emb = preprocess_image(
            face_analysis_model=face_analysis,
            image_path=input_image_path,
            image_size=config.resolution,
        )

        logger.info(f"[{idx}] Processing audio: {input_audio_path}")
        audio_stem = os.path.basename(input_audio_path).split(".")[0]
        cache_dir = os.path.join(output_dir, "audio_preprocess", audio_stem)
        os.makedirs(cache_dir, exist_ok=True)

        input_audio_path_16k = resample_audio(
            input_audio_path,
            os.path.join(cache_dir, f"{audio_stem}-16k.wav"),
        )

        audio_emb, audio_length = preprocess_audio(
            wav_path=input_audio_path_16k,
            num_generated_frames_per_clip=config.num_generated_frames_per_clip,
            fps=config.fps,
            wav2vec_model=config.wav2vec,
            vocal_separator_model=vocal_separator,
            cache_dir=cache_dir,
            device=device,
        )

        logger.info(f"[{idx}] Processing audio emotion")
        audio_emotion, num_emotion_classes = extract_audio_emotion_labels(
            model=weights,
            wav_path=input_audio_path_16k,
            emotion2vec_model=config.emotion2vec,
            audio_length=audio_length,
            device=device,
        )

        logger.info(f"[{idx}] Predicting affect tokens from audio (Audio2Affect)")
        student_audio_emb, _ = preprocess_audio(
            wav_path=input_audio_path_16k,
            num_generated_frames_per_clip=-1,
            fps=config.fps,
            wav2vec_model=config.wav2vec,
            vocal_separator_model=vocal_separator,
            cache_dir=cache_dir,
            device=device,
        )
        with torch.no_grad():
            # (F, 5, 12, 768) -> (F, 128)
            affect_tokens = audio2affect(
                student_audio_emb.unsqueeze(0).to(device=device, dtype=torch.float32)
            ).squeeze(0)

        # Generate video clips
        video_frames = []
        num_clips = audio_emb.shape[0] // config.num_generated_frames_per_clip
        for t in tqdm(range(num_clips), desc=f"[{idx}] Generating video clips"):
            if len(video_frames) == 0:
                past_frames = pixel_values.repeat(config.num_init_past_frames, 1, 1, 1)
                past_frames = past_frames.to(dtype=pixel_values.dtype, device=pixel_values.device)
            else:
                past_frames = video_frames[-1].squeeze(0).permute(1, 0, 2, 3)
                past_frames = past_frames[0 - config.num_past_frames :]
                past_frames = past_frames * 2.0 - 1.0
                past_frames = past_frames.to(dtype=pixel_values.dtype, device=pixel_values.device)

            pixel_values_ref_img = torch.cat([pixel_values, past_frames], dim=0).unsqueeze(0)

            audio_tensor = (
                audio_emb[
                    t * config.num_generated_frames_per_clip : min(
                        (t + 1) * config.num_generated_frames_per_clip, audio_emb.shape[0]
                    )
                ]
                .unsqueeze(0)
                .to(device=audio_proj.device, dtype=audio_proj.dtype)
            )
            audio_tensor = audio_proj(audio_tensor)

            clip_slice = slice(
                t * config.num_generated_frames_per_clip,
                min((t + 1) * config.num_generated_frames_per_clip, audio_emb.shape[0]),
            )
            
            n_frames = config.num_generated_frames_per_clip
            emo_clip = affect_tokens[clip_slice]
            if emo_clip.shape[0] < n_frames:
                emo_clip = torch.cat([emo_clip, emo_clip[-1:].expand(n_frames - emo_clip.shape[0], -1)], dim=0)

            pipeline_output = pipeline(
                ref_image=pixel_values_ref_img,
                audio_tensor=audio_tensor,
                audio_emotion={"emo": emo_clip, "label": audio_emotion[clip_slice]},
                emotion_class_num=num_emotion_classes,
                face_emb=face_emb,
                width=img_size[0],
                height=img_size[1],
                video_length=config.num_generated_frames_per_clip,
                num_inference_steps=config.inference_steps,
                guidance_scale=config.cfg_scale,
                generator=generator,
                is_new_audio=t == 0,
            )
            video_frames.append(pipeline_output.videos)

        video_frames = torch.cat(video_frames, dim=2).squeeze(0)
        video_frames = video_frames[:, :audio_length]

        logger.info(f"[{idx}] Writing: {output_video_path}")
        tensor_to_video(video_frames, output_video_path, input_audio_path_16k, fps=config.fps)

if __name__ == "__main__":
    main()
