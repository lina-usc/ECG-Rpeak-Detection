
# ECG R-Peak Detection Using ODConv1D U-Net

## Overview

This repository provides a PyTorch-based deep learning framework for automatic R-peak detection in electrocardiogram (ECG) signals. The proposed architecture integrates a one-dimensional adaptation of [Omni-Dimensional Dynamic Convolution (ODConv)](https://arxiv.org/abs/2209.07947) into a U-Net architecture to improve temporal feature extraction and R-peak localization.

The framework is particularly designed for ECG signals collected from infants and toddlers during naturalistic behavioral experiments.

## Model Architecture

The ODConv1D U-Net employs an encoder–decoder architecture with skip connections and a multidimensional attention mechanism that dynamically adjusts convolutional kernels along four dimensions:

- Input channels
- Output channels
- Temporal kernel positions
- Kernel banks

The model generates a sample-wise heatmap representing potential R-peak locations, which is subsequently processed to extract individual R-peak indices.

## Key Features

- ECG signal preparation 
- Gaussian heatmap-based target representation.
- Configurable ODConv1D U-Net architecture.
- Conventional 1D U-Net for baseline comparison.
- Model training, and inference.
- R-peak extraction using non-maximum suppression (NMS).
- Performance evaluation using precision, recall, F1-score, and temporal localization error.

## Repository Structure

| File / Directory | Description |
|---|---|
| `ODConv1d.py` | Implementation of ODConv1D and the proposed U-Net architecture. |
| `UNet.py` | Implementation of the conventional 1D U-Net baseline. |
| `pipeline.py` | Dataset loading, model training, inference, and performance evaluation. |
| `Data preparation/` | ECG data preparation resources. |
| `requirements.txt` | Required Python dependencies. |

## Installation

Clone the repository:

```bash
git clone https://github.com/Meysam-shirdel/ECG-Rpeak-Detection.git
cd ECG-Rpeak-Detection
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Prepare the ECG signals and corresponding reference R-peak annotations.
2. Configure the dataset paths, model hyperparameters, and execution settings in `pipeline.py`.
3. Enable the training section to train the model, or provide a trained model checkpoint (`model.pt`) for inference.
4. Configure the computing device according to your hardware.

Run the pipeline:

```bash
python pipeline.py
```

## References

The ODConv1D module implemented in this repository is a one-dimensional adaptation of the Omni-Dimensional Dynamic Convolution (ODConv) originally proposed in:

- Li, C., Zhou, A., & Yao, A. (2022). [Omni-Dimensional Dynamic Convolution](https://arxiv.org/abs/2209.07947). International Conference on Learning Representations (ICLR).

## Acknowledgments

This project is developed as part of ECG signal processing and deep learning research at the [LINA Lab](https://github.com/lina-usc), University of South Carolina.


## Acknowledgments

This project is developed as part of ECG signal processing research at the LINA Lab, University of South Carolina.
