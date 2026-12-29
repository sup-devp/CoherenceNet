# CoherenceNet

### Initial Research Implementation — Lightweight SAR-Based Flood Change Detection

## Overview

CoherenceNet is an initial research implementation of a lightweight deep learning architecture for flood change detection using Sentinel-1 Synthetic Aperture Radar (SAR) imagery.

The project investigates whether competitive flood-detection performance can be achieved using a substantially smaller neural network, rather than relying on computationally expensive architectures with large numbers of parameters.

The initial version, **CoherenceNet V1**, uses a Siamese encoder, a Spatial Dual Path Attention Module (SDPA), and a lightweight decoder to identify flood-related changes between pre-event and post-event SAR images.

## Key Result

On the S1GFloods dataset, CoherenceNet V1 achieved:

| Metric | Result |
|---|---:|
| Test F1 score | 94.84% |
| Parameters | 54,482 |
| Test IoU | 90.19% |
| Test precision | 94.27% |
| Test recall | 95.42% |

The results demonstrate that CoherenceNet V1 can achieve competitive performance with a compact architecture.

For comparison, the Siamese-UNet baseline achieved a test F1 of 95.90% using 74,241 parameters, while SNUNet-CD achieved 95.90% using 515,249 parameters.

CoherenceNet V1 therefore offers a promising balance between detection performance and model size, with particularly strong parameter efficiency.

## Architecture

CoherenceNet V1 consists of three main components:

- **Siamese encoder:** Shared-weight convolutional encoder processes pre-event and post-event SAR images.
- **Spatial Dual Path Attention Module (SDPA):** Captures cross-temporal relationships and feature differences between the two images.
- **Lightweight decoder:** Reconstructs the fused features into a pixel-level flood change prediction map.

The architecture uses Group Normalisation and a compact two-stage encoder-decoder design to keep the parameter count low.

## Dataset

This project uses the publicly available **S1GFloods** dataset, developed for flood detection using Sentinel-1 SAR imagery.

The dataset contains 5,360 bi-temporal image pairs (256 × 256 pixels), covering 46 flood events across six continents between 2015 and 2022.

### Download

The dataset can be accessed through the following official sources:

- [Google Drive – S1GFloods](https://drive.google.com/file/d/1bm_sFfJ05Fryj6Ib1niIidOywljzIEgo/view?usp=sharing)
- [Hugging Face – S1GFloods](https://huggingface.co/datasets/Tamer-Saleh/S1GFloods)
- [Baidu Drive – S1GFloods](https://pan.baidu.com/s/1E4dEJtlQ6xeUDRPGO904KQ?pwd=m6gr)

**Original dataset and research repository:**  
https://github.com/Tamer-Saleh/S1GFlood-Detection

The dataset is not redistributed in this repository. Please refer to the original dataset authors for its terms of use. The authors specify non-commercial and research use.



## Experimental Setup

- Dataset: S1GFloods
- Input resolution: 256 × 256
- Training / validation / test split: 70% / 15% / 15%
- Random split seed: 42
- Loss function: Weighted Binary Cross-Entropy + Dice Loss
- Optimiser: AdamW
- Learning-rate scheduling: Cosine Annealing
- Early stopping: Enabled

The classification threshold is selected using validation data before final test evaluation.

## Baseline Comparison

The initial implementation includes comparisons against six baseline approaches:

- PCA + K-Means
- Siamese-UNet
- FC-Siam-Diff
- SNUNet-CD
- BIT
- ChangeFormer

The comparison explores detection performance, parameter count, inference time and parameter efficiency.

The baseline implementations are simplified reconstructions, as documented in the notebook, rather than claims of exact reproductions of every original published architecture.


The Jupyter Notebook contains the model implementation, data pipeline, training and evaluation procedures, baseline comparisons, result visualisations and Grad-CAM analysis.

## Running the Notebook

1. Obtain the S1GFloods dataset.
2. Install the required dependencies.
3. Place the dataset in the expected folder structure.
4. Open the notebook in Jupyter Notebook or Google Colab.
5. Configure the dataset path if necessary.
6. Execute the notebook cells in order.

## Dependencies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow
- Jupyter Notebook

## Research Direction

This repository represents the initial development stage of CoherenceNet.

The initial results motivate further investigation into lightweight Siamese architectures and attention-based feature fusion for SAR flood change detection.

Future development may explore improvements to feature extraction, temporal fusion, computational efficiency and generalisation across flood datasets.

## References

The baseline architectures are based on the published research cited in the notebook, including work on FC-Siam-Diff, SNUNet-CD, BIT and ChangeFormer.

