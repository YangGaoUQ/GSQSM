
# GS-QSM: Reformulating Quantitative Susceptibility Mapping with Learnable 3D Gaussian Primitives

**IEEE BIBM 2026 | Accepted Paper**

**Zeji Xiong**<sup>1</sup>, Ang Gao<sup>1</sup>, Rui Jin<sup>1</sup>, Ruixi Zhou<sup>3</sup>, Min Zeng<sup>1</sup>, Min Li<sup>1</sup>, Hongfu Sun<sup>2</sup>, Yang Gao<sup>1,*</sup>

<sup>1</sup> School of Computer Science and Engineering, Central South University, Changsha, China  
<sup>2</sup> School of Engineering, University of Newcastle, Callaghan, New South Wales, Australia  
<sup>3</sup> Beijing University of Posts and Telecommunications, Beijing, China  
<sup>*</sup> Corresponding author: Yang Gao (yang.gao@csu.edu.cn)

## Overview

GS-QSM is a fully unsupervised, scan-specific framework for quantitative susceptibility mapping (QSM) based on physics-guided Gaussian splatting. Instead of directly optimizing a dense voxel grid, it represents tissue susceptibility as a collection of continuous, learnable 3D Gaussian primitives. These primitives are optimized using the acquisition-specific QSM dipole forward model, without paired training data or pretrained weights.

The framework combines three complementary components: an explicit Gaussian representation with adaptive density control, a lightweight residual Swin-Unet refiner, and a Confidence-Field Reliability (CFR) module for reliability-guided denoising. Experiments on simulated and in vivo data demonstrate reconstruction fidelity and robustness to varying acquisition orientations and voxel resolutions.

## Motivation and contributions

QSM dipole inversion is ill-posed because the dipole kernel contains zero and near-zero regions in k-space. Changes in acquisition orientation and voxel size also alter the discretized dipole kernel. GS-QSM addresses these challenges through:

- **Continuous susceptibility representation:** voxel-size-aware, anisotropic 3D Gaussian primitives with signed susceptibility amplitudes.
- **Physics-guided scan-specific optimization:** differentiable splatting and adaptive density control under field-domain consistency, without paired training data.
- **Residual refinement and reliability-guided denoising:** a lightweight Swin-Unet corrects residual errors, followed by CFR-guided optimization to suppress noise and improve reconstruction fidelity.

## Method

<p align="center">
  <img src="figures/framework.png" width="880" alt="GS-QSM overall framework and Swin-Unet architecture">
</p>

<p align="center">
  <em>Overall GS-QSM framework and architecture of the lightweight Swin-Unet refiner (Fig. 1).</em>
</p>

### Stage 1 — Gaussian primitive initialization

Gaussian centers are sampled within the brain mask. Each primitive is parameterized by its position, anisotropic covariance, and signed susceptibility amplitude. The measured local field is used as a weak initialization source in the reported experiments.

### Stage 2 — Physics-guided Gaussian optimization

Differentiable splatting converts the Gaussian primitives into a susceptibility map on the acquisition grid. The dipole forward model predicts the local field, and the discrepancy with the measured field guides optimization. Adaptive density control clones small primitives, splits large primitives, and prunes low-contribution or invalid primitives.

### Stage 3 — Refinement and denoising

A lightweight residual Swin-Unet takes the Gaussian-rendered susceptibility map and normalized local-field residual as two-channel input and predicts a susceptibility correction. CFR then estimates a voxel-wise reliability map from the remaining field discrepancy and applies reliability-weighted data fidelity, total variation, and finite-difference regularization to obtain the final susceptibility map.

## Results

### 2019 QSM Challenge

Across four simulation settings, GS-QSM achieved the best average NRMSE, HFEN, and XSIM among the compared methods.

| Method | NRMSE (%) ↓ | HFEN (%) ↓ | XSIM (%) ↑ |
|:--|--:|--:|--:|
| iLSQR | 62.92 | 46.04 | 60.09 |
| MEDI | 51.68 | 40.81 | 73.19 |
| LPCNN | 50.46 | 47.20 | 65.71 |
| INR-QSM | 58.39 | 57.11 | 58.29 |
| MoDIP | 56.94 | 48.28 | 63.51 |
| **GS-QSM** | **47.76** | **38.46** | **75.05** |

*Arithmetic means of the four settings in Table I of the paper. Lower NRMSE and HFEN and higher XSIM indicate better performance.*

<details>
<summary>Full quantitative results (four simulation settings)</summary>

Values are ordered as Sim1SNR1 / Sim1SNR2 / Sim2SNR1 / Sim2SNR2.

| Method | NRMSE (%) ↓ | HFEN (%) ↓ | XSIM (%) ↑ |
|:--|:--|:--|:--|
| iLSQR | 77.88 / 64.51 / 57.57 / 51.70 | 49.07 / 43.82 / 47.07 / 44.19 | 50.51 / 62.32 / 60.53 / 66.98 |
| MEDI | 57.14 / 49.01 / 51.66 / 48.89 | 37.58 / 34.20 / 46.04 / 45.42 | 72.99 / 76.59 / 70.62 / 72.57 |
| LPCNN | 55.57 / 51.75 / 47.61 / 46.91 | 47.97 / 46.52 / 47.63 / 46.69 | 61.20 / 66.37 / 66.99 / 68.28 |
| INR-QSM | 63.69 / 57.78 / 56.78 / 55.32 | 55.17 / 51.38 / 60.94 / 60.95 | 56.29 / 60.30 / 57.54 / 59.04 |
| MoDIP | 65.50 / 55.14 / 55.73 / 51.39 | 47.31 / 45.33 / 50.47 / 49.99 | 57.51 / 67.25 / 62.67 / 66.60 |
| GS-QSM | 53.55 / 46.74 / 46.37 / 44.38 | 38.01 / 35.56 / 37.39 / 42.88 | 73.12 / 78.62 / 73.66 / 74.80 |

</details>

<p align="center">
  <img src="figures/challenge.png" width="880" alt="2019 QSM Challenge visual comparison">
</p>

<p align="center">
  <em>Susceptibility reconstructions and error maps on representative challenge settings (Fig. 3).</em>
</p>

### Ablation study

| Configuration at iteration 300 (Sim1SNR1) | NRMSE (%) ↓ | HFEN (%) ↓ | XSIM (%) ↑ |
|:--|--:|--:|--:|
| Gaussian reconstruction only | 54.19 | 52.79 | 59.57 |
| Gaussian + Swin-Unet | 54.06 | 48.88 | 68.43 |
| Gaussian + Swin-Unet + CFR | **53.55** | **38.01** | **73.12** |

<p align="center">
  <img src="figures/ablation.png" width="720" alt="Ablation study over optimization iterations">
</p>

<p align="center">
  <em>Effects of the Swin-Unet refiner and CFR module (Fig. 2).</em>
</p>

### Robustness to acquisition orientation and resolution

GS-QSM was evaluated on simulated pathological data under different acquisition orientations and spatial resolutions. The mean reconstructed susceptibilities of simulated hemorrhage and calcification lesions were 0.96 ppm and −0.22 ppm, respectively, compared with ground-truth values of 1.00 ppm and −0.20 ppm.

<p align="center">
  <img src="figures/robustness.png" width="880" alt="Reconstruction under different acquisition orientations and resolutions">
</p>

<p align="center">
  <em>Comparisons on simulated pathological data under two acquisition settings (Fig. 4).</em>
</p>

### In vivo reconstruction

GS-QSM preserves tissue contrast and susceptibility structures while reducing visible artifacts in representative healthy, intracranial hemorrhage, multiple sclerosis, and glioblastoma cases.

<p align="center">
  <img src="figures/in_vivo.png" width="880" alt="In vivo reconstruction comparisons">
</p>

<p align="center">
  <em>Representative healthy and pathological in vivo reconstructions (Fig. 5).</em>
</p>

### ROI-based susceptibility analysis

Across five deep gray matter regions (GP, SN, PU, CN, RN) from five healthy subjects, GS-QSM achieved an average susceptibility measurement error of less than 3% relative to COSMOS.

<p align="center">
  <img src="figures/roi.png" width="780" alt="ROI analysis comparing GS-QSM and other methods to COSMOS">
</p>

<p align="center">
  <em>ROI susceptibility measurements with COSMOS as the reference (Fig. 6).</em>
</p>

### Reconstruction time

On the 2019 QSM Challenge Sim2SNR1 case, GS-QSM took 195.6 seconds on an NVIDIA RTX 3090, compared with 289.8 seconds for MoDIP and 1017.5 seconds for INR-QSM in the reported experiment. These are case-specific measurements, not general runtime guarantees.

## Quick start

### Installation

```bash
git clone https://github.com/YangGaoUQ/GSQSM.git
cd GSQSM
conda create -n gsqsm python=3.10
conda activate gsqsm
```

The paper uses Python and PyTorch (version 1.13 or later). Install a PyTorch build compatible with your CUDA environment using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The repository's complete dependency list and tested environment still need to be verified; do not assume that PyTorch alone is sufficient. Run `python recon.py --help` to inspect the available arguments in your checkout.

### Input and reconstruction

GS-QSM expects a preprocessed local field map in NIfTI format (after phase unwrapping and background field removal), not raw wrapped phase. A supplied brain mask must match the local field's matrix size and affine. Make sure the acquisition geometry used to construct the dipole kernel matches the input data.

Example, using your own input paths:

```bash
python recon.py \
  --phi ./data/local_field.nii \
  --mask ./data/mask.nii \
  --out ./outputs/case01 \
  --device cuda
```

The existing repository documentation describes `gsqsm.nii` as the final susceptibility map, normally in a run-specific subdirectory of the output path. The final map corresponds to the last enabled reconstruction stage.

### Paper-reported implementation settings

The following settings are taken from Section II-I of the manuscript; they describe the reported experiments and are not a guarantee that the current `config.py` defaults match them. Check the actual implementation before reproducing Table I.

| Setting | Reported value |
|:--|:--|
| Optimization steps | 300 |
| Initial Gaussian count | 80,000 |
| Initial Gaussian scale | 1.0 mm |
| Initialization source | Local field |
| Initial effective weight | 0.60 |
| Amplitude scale / clipping | 0.075 / 0.025 |
| Maximum splatting radius | 3 voxels |
| Swin-Unet start iteration | 80 |
| Swin-Unet learning rate | 0.002 |
| Residual ratio / clipping | 1.30 / 0.350 |
| CFR iterations / learning rate | 30 / 0.0008 |
| CFR data fidelity / TV / FD weights | 0.06 / 0.02 / 0.01 |

## Repository structure

```text
GSQSM/
├── figures/        # Framework and reconstruction comparisons
├── model/          # Reconstruction model components
├── utils/          # Utility functions
├── config.py       # Configuration
├── recon.py        # Reconstruction entry point
├── train.py        # Optimization implementation
└── README.md
```

## Limitations

The continuous Gaussian representation may introduce smoothing-related bias and limit high-frequency detail recovery. Further work is needed to improve parameter adaptivity, reconstruction efficiency, and validation on larger multi-center datasets. This implementation is intended for research, not clinical diagnosis.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{xiong2026gsqsm,
  title     = {GS-QSM: Reformulating Quantitative Susceptibility Mapping with Learnable 3D Gaussian Primitives},
  author    = {Xiong, Zeji and Gao, Ang and Jin, Rui and Zhou, Ruixi and Zeng, Min and Li, Min and Sun, Hongfu and Gao, Yang},
  booktitle = {2026 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  year      = {2026},
  note      = {Accepted}
}
```

*Provisional citation; DOI and page numbers should be added once the proceedings record is available.*

## Contact

For technical questions, please open an issue in this repository. For correspondence regarding the paper, contact Yang Gao at yang.gao@csu.edu.cn.
