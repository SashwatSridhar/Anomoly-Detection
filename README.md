# MVTec Anomaly Detection: PaDiM vs VAE Comparison

## Overview
Comparative study of PaDiM, Conventional VAE, and U-Net VAE for industrial anomaly detection on the MVTec dataset.

## Key Results
- **PaDiM**: 95.9% AUROC (average across 15 categories)
- **Conv VAE (tuned)**: 63.7% AUROC
- **U-Net VAE**: 47.9% AUROC

## Repository Structure
├── PaDiM.py                          # PaDiM implementation
├── ConventionalVAE.py                # Conventional VAE implementation
├── UNetVAE.py                        # U-Net VAE implementation
├── conventionalVAE_Ablations.py      # Hyperparameter ablation studies
├── evaluate_experiment.py            # Evaluation using MVTec metrics
├── generate_*_anomaly_maps.py        # Anomaly map generation scripts
├── *_util.py                         # Utility functions for metrics
├── requirements.txt                  # Python dependencies
├── ablation_results.json             # Ablation study results
├── padim_metrics/                    # PaDiM evaluation results
├── conv_vae_metrics/                 # Conv VAE results
└── unet_vae_metrics/                 # U-Net VAE results

## Installation

### Requirements
- Python 3.9+
- PyTorch with CUDA 11.8
- See `requirements.txt` for full dependencies

### Setup
```bash
# Clone repository
git clone https://github.com/yourusername/mvtec-anomaly-detection.git
cd mvtec-anomaly-detection

# Install dependencies
pip install -r requirements.txt

# Download MVTec AD dataset
# Place in ./mvtec_anomaly_detection/
# Download from: https://www.mvtec.com/company/research/datasets/mvtec-ad
```

## Usage

### Training PaDiM (No training required, just feature extraction)
```bash
python PaDiM.py
```

### Training Conventional VAE
```bash
python ConventionalVAE.py
```

### Training U-Net VAE
```bash
python UNetVAE.py
```

### Running Ablation Studies
```bash
python conventionalVAE_Ablations.py
```

### Evaluation
```bash
python evaluate_experiment.py
```

## Results

### Method Comparison (AUROC %)
| Method | Bottle | Cable | Carpet | Average |
|--------|--------|-------|--------|---------|
| PaDiM | 99.9 | 92.9 | 98.8 | **97.2** |
| Conv VAE (Tuned) | 79.1 | 75.7 | 36.3 | 63.7 |
| U-Net VAE | 72.7 | 39.2 | 31.9 | 47.9 |

See full report for detailed analysis.

## Key Findings
1. Pre-trained features (PaDiM) significantly outperform reconstruction-based methods
2. Skip connections in U-Net harm anomaly detection by enabling accurate defect reconstruction
3. Hyperparameter tuning improves VAE performance modestly (+6.1%) but cannot close the architectural gap

## References
- Bergmann et al. (2019). MVTec AD Dataset
- Defard et al. (2021). PaDiM Framework
- Kingma & Welling (2014). Variational Autoencoders

