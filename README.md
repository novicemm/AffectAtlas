# AffectAtlas

**[ICLR 2027] AffectAtlas: Structured Neuro-Symbolic Affect Modeling for Emotionally Consistent Talking Face Generation**


AffectAtlas generates a talking-face video from one reference image and a speech recording. It represents emotion with
expressions, facial action units and valence-arousal.

[Model weights on Hugging Face](https://huggingface.co/cheint/affect-atlas)

<p align="center">
  <img src="assets/demo.gif" width="100%" alt="AffectAtlas demo">
</p>

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="Overview of AffectAtlas">
</p>

*Overview of AffectAtlas.*

**Abstract**: *Audio-driven talking-face generation has made substantial progress in visual fidelity, identity preservation,
and lip synchronization. However, existing methods often treat emotion as a weak or isolated conditioning signal, leading to
facial behaviour that is visually plausible but affectively inconsistent with speech. We propose AffectAtlas, a neuro-symbolic
affect modeling framework for emotion-consistent talking-face generation. We model affect as a structured system over three
complementary representations: expressions, action units, valence-arousal. We first construct a probabilistic affect atlas
that captures bidirectional relationships among these affect spaces. We then introduce a teacher-guided atlas adaptation
mechanism to adapt the atlas to talking-face data while preserving its structured prior. Finally, we incorporate
differentiable neuro-symbolic rules to enforce psychologically meaningful consistency among the three affect spaces, and
inject the refined representations into a diffusion-based generator via an emotion-aware A/V module. Extensive quantitative,
qualitative, cross-dataset, ablation and user-study evaluations show that AffectAtlas improves emotion fidelity, temporal
affect alignment, visual quality, and overall perceptual realism compared to state-of-the-art methods.*

<p align="center">
  <img src="assets/atlas.png" width="100%" alt="Neuro-symbolic affect modeling framework">
</p>

*Neuro-symbolic affect modeling framework.*

## Sample Results

| Result 1 | Result 2 |
|:---:|:---:|
| <video src="VIDEO_LINK_1" controls width="100%"></video> | <video src="VIDEO_LINK_2" controls width="100%"></video> |

| Result 3 | Result 4 |
|:---:|:---:|
| <video src="VIDEO_LINK_3" controls width="100%"></video> | <video src="VIDEO_LINK_4" controls width="100%"></video> |

| Result 5 | Result 6 |
|:---:|:---:|
| <video src="VIDEO_LINK_5" controls width="100%"></video> | <video src="VIDEO_LINK_6" controls width="100%"></video> |

## Installation

```bash
conda create -n affectatlas python=3.10 -y
conda activate affectatlas
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt
```

## Model weights

Put all model weights in the `checkpoints` folder:

```bash
huggingface-cli download cheint/affect-atlas --local-dir checkpoints
```

Then set `weights: ./checkpoints` in `configs/inference.yaml`. If you skip this step, `inference.py` downloads the weights
automatically on the first run.

The folder contains:

```
checkpoints/
├── affect-atlas/            
├── audio2affect_student.pt  
└── misc/                    
```


## Inference


```bash
python inference.py \
    --input_image path/to/image.jpg \
    --input_audio path/to/audio.wav \
    --output_dir outputs
```

The video is saved as `outputs/<image name>_<audio name>.mp4`.

For several videos, list the pairs in `configs/inference.yaml` and run `python inference.py`:



## Affect atlas

`atlas/` contains the mappings between expressions, action units and valence-arousal. The estimated statistics are in
`atlas/priors/`. Run these commands from the root of the repository.

```bash
# Optional: estimate the statistics from your own annotations
python -m atlas.build_atlas --csv affect_annotations.csv --out_dir my_priors

# Train the residual adapters on per-frame labels, one .jsonl file per video
python -m atlas.train_adapters --labels_dir path/to/labels --out_dir outputs/atlas

# Compute the 128-D affect token of every frame
python -m atlas.generate_affect_tokens --labels_dir path/to/labels \
    --checkpoint outputs/atlas/atlas_adapters_best.pt --out_dir outputs/affect_tokens
```

To use your own statistics, add `--priors_dir my_priors` to the last two commands. The columns of the CSV file are listed in
`atlas/build_atlas.py`, and the label format is read by `read_clip` in `atlas/dataset.py`.

## Acknowledgements

This code builds on [MEMO](https://github.com/memoavatar/memo) (Apache License 2.0). We also thank the authors of
[diffusers](https://github.com/huggingface/diffusers), [wav2vec 2.0](https://huggingface.co/facebook/wav2vec2-base-960h),
[emotion2vec](https://github.com/ddlBoJack/emotion2vec), [InsightFace](https://github.com/deepinsight/insightface) and
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator). Their models and code keep their own licences.

## Citation

```bibtex
@inproceedings{affectatlas2027,
  title     = {AffectAtlas: Structured Neuro-Symbolic Affect Modeling for Emotionally Consistent Talking Face Generation},
  author    = {Yee, Phyo Thet and Kollias, Dimitrios and Mishra, Sudeepta and Dhall, Abhinav},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
