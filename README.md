# AffectAtlas

<h1 align="center">[ICLR 2027] AffectAtlas: Structured Neuro-Symbolic Affect Modeling for Emotionally Consistent Talking Face Generation</h1>
<div align="center">
    <a href="https://scholar.google.com/citations?user=NRUvavAAAAAJ" target="_blank">Phyo Thet Yee</a><sup>1</sup>&emsp;
    <a href="https://scholar.google.com/citations?user=360Gmc0AAAAJ" target="_blank">Dimitrios Kollias</a><sup>2</sup>&emsp;
    <a href="https://scholar.google.com/citations?user=Kl7JFTgAAAAJ" target="_blank">Sudeepta Mishra</a><sup>1</sup>&emsp;
    <a href="https://scholar.google.com/citations?user=ypusncAAAAAJ" target="_blank">Abhinav Dhall</a><sup>3</sup>
</div>

<br>

<div align="center">
<div class="is-size-5 publication-authors" style="margin-top: 1rem;">
          <span class="author-block"><sup>1</sup>Indian Institute of Technology Ropar,</span>
          <span class="author-block"><sup>2</sup>Queen Mary University of London,</span>
          <span class="author-block"><sup>3</sup>Monash University</span>
</div>
</div>

<br>

<div align="center">
    <a href=""><img src="https://img.shields.io/badge/Project-Page-blue"></a>
    &nbsp;&nbsp;&nbsp;
    <a href="https://huggingface.co/cheint/affect-atlas/tree/main"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-yellow"></a>
    &nbsp;&nbsp;&nbsp;
    <a href=""><img src="https://img.shields.io/badge/Paper-Arxiv-red"></a>
</div>

<br>
<p align="center">
  <img src="assets/demo.gif" width="100%" alt="AffectAtlas demo">
</p>

## 🎏 Abstract
Audio-driven talking-face generation has made substantial progress in visual fidelity, identity preservation,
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

## 💻 Overview
<div align="center">
  <img src="assets/pipeline.png" width="800" alt="overview></img>
  <br>
</div>
<br>

<div align="center">
  <img src="assets/atlas.png" width="800" alt="Neuro-symbolic affect modeling framework"></img>
  <br>
</div>
<br>


## ⚙️ Installation

- System requirement: Ubuntu 20.04/Ubuntu 22.04, CUDA-compatible GPU, python 3.10
- Tested GPUs: A100
  
```bash
git clone https://github.com/novicemm/AffectAtlas.git
cd AffectAtlas
conda create -n affectatlas python=3.10 -y
conda activate affectatlas
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt
```


## Model weights
The required model weights are downloaded automatically from [Hugging Face](https://huggingface.co/cheint/affect-atlas) the first time you run inference.py. No additional setup is required.

Alternatively, if you prefer to download the weights manually, run:

```bash
huggingface-cli download cheint/affect-atlas --local-dir checkpoints
```
Then, specify the local checkpoint directory in configs/inference.yaml:
```yaml
weights: ./checkpoints
```

The directory structure should look like this:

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
