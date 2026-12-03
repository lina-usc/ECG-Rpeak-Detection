# **ECG R-Peak Detection**

This is the pipeline for training a 1D Omni-Dimentional Convolutional Neural Network to detect R-Peaks from ECG signal.

## ODConv

ODConv introduces a multi-dimensional attention mechanism with a parallel strategy to learn diverse attentions for convolutional kernels along all four dimensions of the kernel space. Here, we leverages one-dimensional adaptation of ODConv to detect ECG R-peaks. This repository provides training and inference steps of this task.







# ECG R-Peak Detection Using ODConv1D U-Net

## Overview

This repository provides a PyTorch-based deep learning framework for automatic R-peak detection in electrocardiogram (ECG) signals. The proposed architecture integrates a one-dimensional adaptation of Omni-Dimensional Dynamic Convolution (ODConv1D) into a U-Net architecture to improve temporal feature extraction and R-peak localization.

The framework is designed particularly for ECG signals collected from infants and toddlers during naturalistic behavioral experiments.

## Model Architecture

The ODConv1D U-Net employs an encoder–decoder architecture with skip connections and a multidimensional attention mechanism that dynamically adjusts convolutional kernels along four dimensions:

- Input channels
- Output channels
- Temporal kernel positions
- Kernel banks

The model generates a sample-wise heatmap representing potential R-peak locations, which is subsequently processed to extract individual R-peak indices.

## Key Features

- ECG signal preparation and preprocessing.
- Gaussian heatmap-based target representation.
- Configurable ODConv1D U-Net architecture.
- Conventional 1D U-Net for baseline comparison.
- Model training, validation, and inference.
- R-peak extraction using non-maximum suppression (NMS).
- Performance evaluation using precision, recall, F1-score, and temporal localization error.

## Repository Structure

| File / Directory | Description |
|---|---|
| `ODConv1d.py` | Implementation of ODConv1D and the proposed U-Net architecture. |
| `UNet.py` | Conventional 1D U-Net baseline architecture. |
| `pipeline.py` | Dataset loading, model training, inference, and performance evaluation. |
| `Data preparation/` | ECG data preparation resources. |
| `requirements.txt` | Required Python dependencies. |

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Meysam-shirdel/ECG-Rpeak-Detection.git
cd ECG-Rpeak-Detection
pip install -r requirements.txt
```

## Usage

Prepare the ECG signals and corresponding reference R-peak annotations. Configure the dataset paths, model parameters, and training or inference settings in `pipeline.py`.

For inference, provide a trained model checkpoint (`model.pt`).

```bash
python pipeline.py
```

## Acknowledgments

This project is developed as part of ECG signal processing research at the LINA Lab, University of South Carolina.
