# ADD-CLIP: Deception Detection Meets Vision-Language Models

Official PyTorch implementation of **"Deception Detection Meets Vision-Language Models"** (International Journal of Computer Vision, 2026).

ADD-CLIP adapts a frozen CLIP ViT-B/16 backbone to video-based deception detection with:

- a temporal-aware visual prompt;
- a micro-difference-aware visual prompt;
- facial-level and AU-level domain descriptions; and
- learnable dual text prompts.

The implementation supports the DOLOS, Bag-of-Lies, and MU3D evaluation protocols used in the paper. Dataset videos and pretrained weights are not included.

## Repository layout

```text
annotations/     Dataset split files (paths are relative to each face-frame root)
classes/         Facial-level and AU-level text descriptions
scripts/         Reproducible training and evaluation launchers
training/        ADD-CLIP model, optimization, and evaluation code
video_dataset/   Frame loading, sampling, and augmentation
```

## Environment

The experiments were developed with Python 3.8 and a ViT-B/16 CLIP checkpoint.

```bash
conda create -n addclip python=3.8 -y
conda activate addclip
pip install -r requirements.txt
```

The historical development environment used pre-release PyTorch packages. For a reproducible modern setup, install a CUDA-compatible PyTorch and torchvision build first, then install the remaining packages from `requirements.txt`.

## Data preparation

1. Obtain the datasets from their official providers.
2. Extract and align faces with AlphaPose as described in the paper.
3. Save each video as one directory of ordered RGB frames resized to 224 x 224 pixels. Frame names must end in a numeric index, for example `frame_0001.jpg`.
4. Set `--data_root` to the directory containing those per-video directories.

Each annotation line uses:

```text
relative_video_directory  label
```

where label `0` denotes truthful and label `1` denotes deceptive. The included DOLOS, Bag-of-Lies, and MU3D lists contain relative video-directory names and preserve the experimental folds.

### MU3D demographic-group protocol

MU3D contains 80 participants and 320 videos. Participant identifiers use four demographic-group prefixes: `BF`, `BM`, `WF`, and `WM`. Each group contains 20 participants and 80 videos, balanced between 40 truthful and 40 deceptive samples.

For each MU3D fold, one complete group is held out for testing and the other three groups are used for training:

| Fold | Test group | Train groups | Train / test videos |
| --- | --- | --- | --- |
| BF | BF | BM, WF, WM | 240 / 80 |
| BM | BM | BF, WF, WM | 240 / 80 |
| WF | WF | BF, BM, WM | 240 / 80 |
| WM | WM | BF, BM, WF | 240 / 80 |

## Pretrained backbone

Place a CLIP ViT-B/16 PyTorch state dictionary at:

```text
pretrained/clip_pretrained.pth
```

The checkpoint is loaded with `strict=False` because ADD-CLIP introduces additional prompt parameters.

## Training

Run one fold on a single GPU:

```bash
bash scripts/train_dolos.sh 1 /path/to/DOLOS/face
bash scripts/train_bol.sh 1 /path/to/BagOfLies/face
bash scripts/train_mu3d.sh BF /path/to/MU3D/face
```

For DOLOS and Bag-of-Lies, the first argument is the fold (`1`, `2`, or `3`). For MU3D, it is the held-out group (`BF`, `BM`, `WF`, or `WM`). The second argument is the dataset face-frame root. You can also invoke `training/train.py` directly; use `python training/train.py --help` for all options.

The paper reports the average over the three official DOLOS splits, three Bag-of-Lies splits, and four MU3D demographic-group folds. To run all MU3D folds sequentially:

```bash
bash scripts/run_mu3d_4fold.sh /path/to/MU3D/face
```

Training uses 8 uniformly sampled frames, 100 epochs, an initial learning rate of `1e-4`, cosine annealing, and CLIP normalization.

## Evaluation

Pass a saved checkpoint to the evaluation script:

```bash
bash scripts/eval.sh \
  checkpoints/dolos/fold1/checkpoint-100.pth \
  annotations/DOLOS_test_v1.txt \
  /path/to/DOLOS/face
```

Evaluation reports accuracy, macro-F1, and ROC-AUC. ROC-AUC is computed from the deceptive-class probability.

## Citation

```bibtex
@article{zhu2026deception,
  title   = {Deception Detection Meets Vision-Language Models},
  author  = {Zhu, Dongliang and Hu, Ruimin and Wang, Mei and Guo, Xiang and Liao, Liang and Ye, Mang},
  journal = {International Journal of Computer Vision},
  volume  = {134},
  pages   = {349},
  year    = {2026},
  doi     = {10.1007/s11263-026-02932-x}
}
```

## Acknowledgements and license

This code builds on Vita-CLIP and related open-source CLIP/video-recognition implementations. Please retain the upstream notices in `LICENSE.md` and cite the corresponding projects when using this repository. The datasets remain subject to their original licenses and terms of use.

