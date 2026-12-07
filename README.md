# Retinal Vessel Segmentation with Hybrid Transformer U-Net and Directional Edge-Aware Convolution


A PyTorch-based framework for retinal vessel segmentation that combines U-Net, Transformer-based contextual modeling, and directional edge-aware convolution.

This project compares four deep learning architectures on the DRIVE dataset to investigate the effectiveness of global contextual information and directional feature enhancement in retinal vessel segmentation.

**Authors:** Yihang Liu, Hongjun Guo  

## Project Structure

```text
Retinal-Vessel-Segmentation/
├── main_experiment.py       # Main experimental pipeline
├── models.py                # Model architectures
├── trainer.py               # Data preprocessing and training
├── losses.py                # Loss functions
├── metrics.py               # Evaluation metrics
├── comparison.py            # Model comparison
├── visualization.py         # Result visualization
├── MLSP_Project.ipynb       # Experimental notebook
├── example/
│   ├── Figures/             # Experimental figures
│   └── Result/              # Quantitative results
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

### 1. Installation

```bash
git clone https://github.com/yljhuhw/Retinal-Vessel-Segmentation.git
cd Retinal-Vessel-Segmentation
pip install -r requirements.txt
```

### 2. Dataset Preparation

Download the [DRIVE dataset](https://drive.grand-challenge.org/) and organize it as follows:

```text
datasets/
└── DRIVE/
    └── training/
        ├── images/
        ├── 1st_manual/
        └── mask/
```

The preprocessing pipeline includes green-channel extraction, CLAHE, intensity normalization, and patch extraction.

A total of 150,000 patches of size 64 × 64 are generated and divided into training and validation subsets with a ratio of 90:10.

### 3. Training

Train all four models:

```bash
python main_experiment.py --epochs 20 --batch-size 64 --lr 0.0005 --disable-early-stop
```

Train a specific model:

```bash
python main_experiment.py --models unet
python main_experiment.py --models transunet
python main_experiment.py --models unet_eam
python main_experiment.py --models transunet_eam
```

## Supported Dataset

- [DRIVE](https://drive.grand-challenge.org/): Digital Retinal Images for Vessel Extraction.

The original dataset is not included in this repository and should be downloaded separately.

## Models

Four segmentation architectures are implemented:

- **U-Net:** A conventional CNN-based encoder-decoder architecture with skip connections.
- **TransU-Net:** A hybrid architecture incorporating a Transformer bottleneck into U-Net.
- **U-Net + EAM:** U-Net enhanced with directional Gabor-inspired convolution and channel attention.
- **TransU-Net + EAM:** A combination of Transformer-based contextual modeling and directional edge-aware feature enhancement.

| Model | Transformer | EAM | Deep Supervision |
|---|:---:|:---:|:---:|
| U-Net | No | No | No |
| TransU-Net | Yes | No | No |
| U-Net + EAM | No | Yes | Yes |
| TransU-Net + EAM | Yes | Yes | Yes |

## Experimental Settings

| Parameter | Setting |
|---|---|
| Dataset | DRIVE |
| Patch Size | 64 × 64 |
| Number of Patches | 150,000 |
| Training / Validation | 90% / 10% |
| Optimizer | Adam |
| Learning Rate | 0.0005 |
| Batch Size | 64 |
| Epochs | 20 |
| LR Scheduler | Cosine Annealing |
| Loss Function | Dice + Focal Loss |

## Results

### Quantitative Results

| Model | Dice ↑ | IoU ↑ | Accuracy ↑ | Boundary F1 ↑ | ASSD ↓ | AUC ↑ |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | **0.9177** | **0.8543** | **0.9858** | **0.9787** | **0.9158** | **0.9978** |
| TransU-Net | 0.9135 | 0.8476 | 0.9851 | 0.9769 | 0.9493 | 0.9976 |
| U-Net + EAM | 0.9015 | 0.8287 | 0.9829 | 0.9740 | 1.0748 | 0.9971 |
| TransU-Net + EAM | 0.9080 | 0.8384 | 0.9838 | 0.9768 | 0.9732 | 0.9974 |

U-Net achieves the best reported overall performance, while the Transformer and EAM variants demonstrate competitive segmentation results.

The current experimental pipeline uses patch-level validation rather than independent full-image testing.

### Training Curves

<p align="center">
  <img src="example/Figures/training_curves.png" width="90%">
</p>

### ROC Curves

<p align="center">
  <img src="example/Figures/roc_curves.png" width="80%">
</p>

### Segmentation Results

<p align="center">
  <img src="example/Figures/segmentation_results.png" width="95%">
</p>

### Error Maps

<p align="center">
  <img src="example/Figures/error_maps.png" width="95%">
</p>

Green: True Positive | Red: False Positive | Blue: False Negative | Black: True Negative

Detailed experimental results are available in [example/Result](example/Result/).

## Conclusion

This project investigates the effectiveness of Transformer-based contextual modeling and directional edge-aware convolution for retinal vessel segmentation.

The experimental results demonstrate that conventional U-Net remains a strong baseline. Further research is needed to improve thin-vessel segmentation and evaluate model generalization on independent images and datasets.

## References

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation](https://arxiv.org/abs/2102.04306)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)
- [DRIVE Dataset](https://drive.grand-challenge.org/)

## License

This project is intended for academic and research purposes.

The DRIVE dataset is subject to its original terms of use. No open-source license has been granted at this time.
