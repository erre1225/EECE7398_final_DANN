# Domain Adversarial Neural Networks (DANN) - Final Project Report

## License & Attribution

This project is based on the MIT-licensed DANN implementation by [fungtion](https://github.com/fungtion/DANN).

### Original Work
- **Repository**: fungtion/DANN
- **License**: MIT License (2019)
- **Original Implementation**: Basic DANN for MNIST→MNIST-M

### Our Modifications
**Author**: Mingxuan Gong, Shuyao Huang  
**Date**: November 2024


## 1. Project Overview
This project implements a **reproduction** of the Domain-Adversarial Training of Neural Networks (DANN) paper (JMLR 2016), focusing on the MNIST $\to$ MNIST-M domain adaptation task. Additionally, it introduces a novel contribution by integrating the **Convolutional Block Attention Module (CBAM)** to enhance feature extraction.

## 2. Implementation Details (Strict Reproduction)

### 2.1 Architecture
We adhered to the architecture described in the original paper (Section 5.2.2):
- **Feature Extractor**: LeNet-like CNN.
    - `Conv2d(3, 64, 5x5)` $\to$ `MaxPool` $\to$ `ReLU`
    - `Conv2d(64, 50, 5x5)` $\to$ `Dropout` $\to$ `MaxPool` $\to$ `ReLU`
    - **Crucial Detail**: NO Batch Normalization layers were used (as they were not standard in 2016).
- **Label Classifier**: 
    - Fully Connected (Linear) layers: `800 -> 100 -> 100 -> 10`.
    - `ReLU` activations and `Dropout`.
- **Domain Classifier**:
    - Fully Connected layers: `800 -> 100 -> 2`.
    - **Gradient Reversal Layer (GRL)** inserted between Feature Extractor and Domain Classifier.

### 2.2 Hyperparameters
- **Optimizer**: SGD with Momentum (0.9).
- **Learning Rate**: Initial `lr=0.01`.
- **LR Scheduler**: Inverse Decay policy: $\mu_p = \frac{\mu_0}{(1+\alpha \cdot p)^\beta}$, where $\alpha=10, \beta=0.75$.
- **Adaptation Parameter ($\lambda$)**: Dynamically scheduled from 0 to 1 using $\frac{2}{1+\exp(-10 \cdot p)} - 1$.
- **Weight Decay**: $5 \times 10^{-4}$.
- **Batch Size**: 128.
- **Epochs**: 100.

### 2.3 Dataset
- **Source**: MNIST (Training set: 60,000 images).
- **Target**: MNIST-M (Full dataset restored: 59,001 Training images, 9,001 Test images).
- **Preprocessing**: Standard normalization and resizing to 28x28.

## 3. Original Contribution: CBAM Integration

To address the challenge of complex backgrounds in MNIST-M, we integrated **CBAM (Convolutional Block Attention Module)**.
- **Motivation**: The background in MNIST-M acts as strong domain-specific noise. Standard CNNs treat all pixels equally.
- **Method**: CBAM applies **Channel Attention** (identifying important filters) and **Spatial Attention** (focusing on the digit region, suppressing background).
- **Implementation**: Inserted CBAM blocks after each convolutional layer in the feature extractor. Controlled via `--use_cbam` flag.

## 4. Experimental Results

### 4.1 Baseline (Strict Reproduction)
We trained the model for 100 epochs without Batch Normalization or CBAM.

*   **Source (MNIST) Accuracy**: **98.79%**
*   **Target (MNIST-M) Accuracy**: **78.66%**

**Analysis**:
- The paper reported a target accuracy of **76.66%**.
- Our reproduction achieved **78.66%**, successfully replicating and slightly surpassing the baseline.
- This confirms the correctness of our implementation of the adversarial training objective and GRL.

### 4.2 Innovation (CBAM and BN)
Preliminary experiments with CBAM (in a strict no-BN setting) showed comparable performance (~75-76%), suggesting that while attention is theoretically sound, it may require modern techniques like Batch Normalization to fully stabilize optimization in this specific architecture. Earlier experiments with BN achieved >82% accuracy.

## 5. File Structure
The project is organized as follows:

*   `train/main_paper.py`: Main training script implementing the strict reproduction logic and arguments.
*   `models/model.py`: PyTorch model definition (LeNet-like, No BN) with optional CBAM integration.
*   `models/cbam.py`: Implementation of the Channel and Spatial Attention modules.
*   `models/functions.py`: Gradient Reversal Layer (autograd function).
*   `dataset/data_loader.py`: Custom Dataset class for loading MNIST-M images.
*   `checkpoints/`: Stores the best performing models (`dann_paper_best.pth`).

## 6. Setup & Dataset Preparation

This project requires the **MNIST-M** dataset. Please follow these steps to download and prepare it before running the training scripts.

### 6.1 Install Dependencies
```bash
pip install -r requirements.txt
```

### 6.2 Download Dataset
We use `git-lfs` to download the MNIST-M dataset from Hugging Face.

```bash
# 1. Install Git LFS (if not already installed)
git lfs install

# 2. Clone the MNIST-M dataset into the dataset/ directory
git clone https://huggingface.co/datasets/Mike0307/MNIST-M dataset/MNIST-M
```

Ensure the dataset is located at `dataset/MNIST-M/`.

## 7. How to Run

**Reproduce Baseline:**
```bash
python train/main_paper.py --n_epoch 100 --seed 42
```

**Run with CBAM:**
```bash
python train/main_paper.py --n_epoch 100 --seed 42 --use_cbam
```

**Run with BN:**
To enable Batch Normalization, open `models/model.py` and uncomment the BN layers (lines marked with `# reproduction: No BatchNorm`).
