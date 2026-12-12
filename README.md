# HGC-Net: Hybrid Gated Context Network for Underwater Image Restoration

Official code for *"A hierarchical network combining spatially constrained transposed attention and gated residual refinement for underwater image restoration"*.

Mendu Venkata Siva Ram, Banavath Balu Naik, Tirumalasetti Supraja, Kankanala Srinivas (VIT-AP University)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25126684.svg)](https://doi.org/10.5281/zenodo.25126684)

![Architecture](assets/architecture.png)

## Highlights

- **SCTA** (Spatially Constrained Transposed Attention): channel-wise attention with a depthwise convolution and a learned spatial gate on the query.
- **GRB** (Gated Residual Block): split-gate local refinement, related to GDFN.
- **Loss**: Charbonnier + 0.05 × Laplacian edge + 0.01 × FFT.
- **Size**: 4.303 M parameters, 38.29 G MACs (76.57 GFLOPs) at 256 × 256.

![SCTA module](assets/scta.png)

## Results

Values reported in the paper, from single training runs.

| Dataset | PSNR (dB) | SSIM | FSIM | NIQE ↓ | UIQM | UCIQE |
|---|---|---|---|---|---|---|
| UIEB | 26.2472 | 0.9278 | 0.9623 | 4.2661 | 4.6589 | 0.6287 |
| EUVP Scenes | 31.0655 | 0.9329 | 0.9611 | 5.3398 | 5.9812 | 0.5870 |
| EUVP ImageNet | 27.0550 | 0.8724 | 0.9357 | 6.2459 | 5.4581 | 0.6088 |

This repository ships the **UIEB** checkpoint only.

### Comparison on UIEB

![Comparison on UIEB](assets/comparison_uieb.png)

### Sample outputs (UIEB test set)

![Sample outputs](assets/sample_outputs.png)

The individual images are in [`samples/uieb/`](samples/uieb).

## Installation

```bash
git clone https://github.com/venkatasivarammendu-hub/HGC-Net-Underwater-Image-Restoration.git
cd HGC-Net-Underwater-Image-Restoration
pip install -r requirements.txt
```

## Quick start

Restore your own images with the trained model:

```bash
python infer.py --input path/to/images --out restored
```

## Dataset

Download [UIEB](https://li-chongyi.github.io/proj_benchmark.html) and arrange paired images with matching file names:

```
data/UIEB/
├── trainA/   # degraded, 562 images
├── trainB/   # reference, 562 images
├── valA/     # degraded, 242 test images
└── valB/     # reference, 242 test images
```

The experiments use 804 of the 890 UIEB pairs, renamed `0000`–`0803`: `0000`–`0561` for training and `0562`–`0803` for testing. The released outputs are 256 × 256. Of the 562 training pairs, 506 are used for optimisation and 56 for checkpoint selection (see [`results/uieb/split.json`](results/uieb/split.json)).

## Training

```bash
python train.py --train-input data/UIEB/trainA --train-gt data/UIEB/trainB --out runs/uieb
```

Settings are in [`configs/uieb.json`](configs/uieb.json): 200 epochs, batch size 4, AdamW, cosine learning rate from 1e-4 to 1e-6, seed 2026. Training resumes from `last.pth` if it exists; pass `--fresh` to restart.

![Training curves](results/uieb/training_curves.png)

## Evaluation

```bash
python test.py --test-input data/UIEB/valA --test-gt data/UIEB/valB
```

This saves restored images and reports PSNR and SSIM, plus LPIPS and FSIM when `lpips` and `piq` are installed. NIQE, UIQM and UCIQE are not computed by this code.

## Complexity

```bash
python benchmark.py
```

The paper reports 71.5 ms per image (13.98 FPS) at 256 × 256 on an NVIDIA Tesla T4.

## Checkpoint

[`checkpoints/hgcnet_uieb_best.pth`](checkpoints/hgcnet_uieb_best.pth): best validation loss (epoch 137 of 200). Contains model weights and config, without optimiser state.

## Implementation notes

- Skip connections are plain element-wise additions.
- Q and K are L2-normalised before the channel-affinity product.
- The GRB residual connection is applied once, in the LFR block.

## Repository layout

```
hgcnet/          model, losses, data, metrics, utilities
configs/         training configuration
checkpoints/     trained UIEB weights
results/uieb/    training log, data split, curves
samples/uieb/    restored test images
assets/          figures used in this README
train.py  test.py  infer.py  benchmark.py
```

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

We thank the authors of [UIEB](https://li-chongyi.github.io/proj_benchmark.html) and [EUVP](https://irvlab.cs.umn.edu/resources/euvp-dataset). Dataset images remain subject to their original terms.
