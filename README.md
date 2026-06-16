# Water Detection from Satellite Images using DeepLabV3+

A deep learning project for semantic segmentation of water bodies (lakes and canals) from satellite imagery using DeepLabV3+ with ResNet50 backbone.

## Overview

This project implements a state-of-the-art semantic segmentation model to detect and delineate water bodies from satellite images. The model is trained to distinguish water regions with high precision, using advanced loss functions and evaluation metrics specifically designed for water body detection.

**Key Features:**
- Satellite image analysis for water detection
- DeepLabV3+ architecture with ResNet50 backbone
- Multi-metric evaluation (Dice, clDICE, IoU)
- Data augmentation with rotations and normalization
- Efficient PyTorch implementation with CUDA support
- Learning rate scheduling and checkpoint management

## Installation

### Prerequisites

- Python 3.12 or higher
- CUDA 11.8+ (for GPU acceleration, optional)
- pip or uv package manager

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd is_projekat
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   
   Using pip:
   ```bash
   pip install -e .
   ```
   
   Or using uv:
   ```bash
   uv pip install -e .
   ```

4. **Verify installation:**
   ```bash
   python -c "import torch; print(f'PyTorch {torch.__version__} - CUDA Available: {torch.cuda.is_available()}')"
   ```

### Required Dependencies

The project requires the following key packages (see `pyproject.toml` for full list):

- **PyTorch**: `torch>=2.12.0`, `torchvision>=0.27.0`
- **Image Processing**: `opencv-python>=4.13.0`, `pillow>=12.2.0`, `albumentations>=2.0.8`
- **Data Science**: `numpy>=2.4.6`, `pandas>=3.0.3`, `scikit-image>=0.26.0`
- **Utilities**: `matplotlib>=3.11.0`, `tqdm>=4.68.2`

## Dataset Structure

The project uses a custom dataset organized in the following structure:

```
data/
├── train/
│   ├── images/          # Training satellite images
│   └── masks/           # Corresponding water masks (binary)
├── val/
│   ├── images/          # Validation images
│   └── masks/           # Validation masks
└── test/
    ├── images/          # Test images
    └── masks/           # Test masks (ground truth)
```

### Data Format

- **Images**: RGB satellite images (format: PNG/JPG)
- **Masks**: Binary masks where:
  - `255` (white) = Water pixels
  - `0` (black) = Non-water pixels
- **Input Size**: 256×256 pixels (resized during preprocessing)

### Data Augmentation

The dataset includes automatic augmentation during training:

- **Rotations**: 0°, 90°, 180°, 270° (4x dataset multiplication)
- **Normalization**: ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Validation/Test**: No augmentation, only normalization

## Model Architecture

### DeepLabV3+ Overview

DeepLabV3+ is a state-of-the-art semantic segmentation architecture that combines:

- **Backbone**: ResNet50 for feature extraction
- **Atrous Spatial Pyramid Pooling (ASPP)**: Multi-scale feature capture
- **Decoder**: Combines low-level and high-level features for precise boundaries
- **Custom Head**: Single-channel output for binary water segmentation

### Model Configuration

```python
# From src/model.py
Model: DeepLab (DeepLabV3+)
Backbone: ResNet50 (no pre-trained weights)
Input Channels: 3 (RGB)
Output Channels: 1 (Binary segmentation)
Output Size: Same as input (256×256)
```

### Architecture Details

The model processes input as follows:

1. **Backbone (ResNet50)**: Extracts multi-scale features
2. **ASPP Module**: Applies atrous convolutions at multiple rates (6, 12, 18)
3. **Decoder**: Upsamples and combines features
4. **Custom Head**: Projects to single-channel output for water segmentation

## Training Configuration

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| **Learning Rate** | 1e-4 |
| **Batch Size** | 8 |
| **Epochs** | 100 |
| **Optimizer** | Adam |
| **Loss Function** | BCEDiceLoss |
| **Scheduler** | ReduceLROnPlateau |
| **Device** | CUDA (if available) |

### Loss Function: BCEDiceLoss

The training uses a custom combined loss function:

```
BCEDiceLoss = BCE_Loss + Dice_Loss
```

Where:
- **BCE Loss**: Binary Cross-Entropy for pixel-wise classification
- **Dice Loss**: 1 - Dice Score, penalizes false positives and false negatives equally

This combination improves model robustness for imbalanced segmentation tasks.

### Learning Rate Scheduling

The learning rate is dynamically adjusted using `ReduceLROnPlateau`:
- **Monitoring**: Validation loss
- **Factor**: 0.5 (reduce by 50% when loss plateaus)
- **Patience**: 3 epochs without improvement

## Training

### Running Training

To train the model from scratch or resume from a checkpoint:

```bash
python src/train.py
```

### Configuration

Edit the following variables in `src/train.py`:

```python
LEARNING_RATE = 1e-4        # Initial learning rate
BATCH_SIZE = 8              # Batch size (adjust based on GPU memory)
NUM_EPOCHS = 100            # Total epochs
START_EPOCH = 20            # Resume from epoch (set to 0 for fresh start)
DEVICE = "cuda"             # or "cpu" for CPU training
```

### Data Directories

Ensure your data is organized as:

```python
TRAIN_IMG_DIR = "data/train/images"
TRAIN_MASK_DIR = "data/train/masks"
VAL_IMG_DIR = "data/val/images"
VAL_MASK_DIR = "data/val/masks"
```

### Output

Training produces:
- **Model Checkpoints**: Latest and best models saved as `.pth` files
- **Training Logs**: Console output with loss and Dice score per epoch
- **Visualization**: Prediction grids saved to `saved_images_deeplab_part2/`

## Inference

### Running Inference on Test Data

To evaluate the model on test images:

```bash
python src/evaluate.py
```

### Pre-trained Models

The repository includes pre-trained DeepLabV3+ models:

```
verzije_za_dokumentaciju/deeplabv3/
├── deeplab_best.pth        # Best validation model
└── deeplab_latest.pth      # Latest checkpoint
```

### Custom Inference Example

```python
import torch
from src.model import DeepLab
from src.dataset import get_transforms
from PIL import Image
import numpy as np

# Load model
model = DeepLab(in_channels=3, out_channels=1)
model.load_state_dict(torch.load('verzije_za_dokumentaciju/deeplabv3/deeplab_best.pth'))
model.eval()

# Load and preprocess image
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

image = Image.open('path/to/satellite/image.jpg').convert('RGB')
transforms = get_transforms()
image_tensor = transforms(image=np.array(image))['image'].unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    output = model(image_tensor)
    pred_mask = torch.sigmoid(output) > 0.5  # Binary threshold at 0.5

# Save prediction
pred_mask_np = pred_mask.squeeze().cpu().numpy() * 255
Image.fromarray(pred_mask_np.astype(np.uint8)).save('prediction.png')
```

## Evaluation Metrics

The model is evaluated using multiple metrics designed for segmentation tasks:

### 1. Dice Score (F1 Score)

Measures overlap between predicted and ground truth masks:

$$\text{Dice} = \frac{2 \times |X \cap Y|}{|X| + |Y|}$$

**Range**: 0 to 1 (higher is better)

### 2. clDICE (Centerline Dice Coefficient)

Evaluates connectivity and skeleton-level overlap, important for elongated structures:

$$\text{clDICE} = \frac{2 \times T_{prec} \times T_{sens}}{T_{prec} + T_{sens}}$$

Where:
- $T_{prec}$ = precision of predicted skeleton overlap
- $T_{sens}$ = sensitivity of target skeleton overlap

**Range**: 0 to 1 (higher is better) | **Use Case**: Canal and river detection

### 3. Intersection over Union (IoU)

Measures the ratio of intersection to union:

$$\text{IoU} = \frac{|X \cap Y|}{|X \cup Y|}$$

**Calculated for:**
- **IoU Lake**: IoU specifically for lake regions
- **IoU Canal**: IoU specifically for canal regions

**Range**: 0 to 1 (higher is better)

### 4. Loss Function (BCE + Dice)

Combined loss for training:

$$\text{Loss} = \text{BCE} + (1 - \text{Dice})$$

**Range**: 0 to 2 (lower is better)

## Project Structure

```
is_projekat/
├── README.md                          # Project documentation
├── pyproject.toml                     # Project configuration & dependencies
├── main.py                            # Entry point
│
├── src/
│   ├── __init__.py
│   ├── model.py                       # DeepLabV3+ architecture
│   ├── dataset.py                     # WaterDataset class & transforms
│   ├── train.py                       # Training loop & scheduler
│   ├── evaluate.py                    # Evaluation metrics & inference
│   ├── metrics.py                     # Custom metric functions
│   └── utils.py                       # Utility functions
│
├── data/
│   ├── train/
│   │   ├── images/                    # Training satellite images
│   │   └── masks/                     # Training water masks
│   ├── val/
│   │   ├── images/                    # Validation images
│   │   └── masks/                     # Validation masks
│   └── test/
│       ├── images/                    # Test images
│       └── masks/                     # Test ground truth
│
├── notebooks/
│   └── training.ipynb                 # Jupyter notebook for experimentation
│
├── evaluation_outputs/                # Model evaluation results
│   ├── DeepLabV3_Best/
│   └── DeepLabV3_Latest/
│
└── verzije_za_dokumentaciju/          # Pre-trained model checkpoints
    └── deeplabv3/
        ├── deeplab_best.pth           # Best model
        └── deeplab_latest.pth         # Latest checkpoint
```

## Quick Start Guide

### 1. Setup (One-time)

```bash
# Clone and navigate
git clone <repository-url>
cd is_projekat

# Create virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .
```

### 2. Prepare Data

Organize your satellite images and masks in:
- `data/train/images/` and `data/train/masks/`
- `data/val/images/` and `data/val/masks/`
- `data/test/images/` and `data/test/masks/`

### 3. Train Model

```bash
# Start fresh training
python src/train.py

# Or resume from checkpoint by adjusting START_EPOCH in src/train.py
```

### 4. Evaluate Model

```bash
# Run evaluation on test set
python src/evaluate.py
```

### 5. Use Pre-trained Model

```bash
# Load and predict with best model
python -c "
import torch
from src.model import DeepLab

model = DeepLab()
model.load_state_dict(torch.load('verzije_za_dokumentaciju/deeplabv3/deeplab_best.pth'))
print('Model loaded successfully!')
"
```

## Troubleshooting

### CUDA Not Available

If GPU acceleration is not detected:

```bash
# Check PyTorch CUDA support
python -c "import torch; print(torch.cuda.is_available())"

# If False, reinstall PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory (OOM)

Reduce batch size in `src/train.py`:

```python
BATCH_SIZE = 4  # Reduce from 8
```

### Data Loading Issues

Ensure data structure:

```bash
# Verify data exists
ls data/train/images/ | head -5
ls data/train/masks/ | head -5
```

Ensure image and mask filenames match and are sorted identically.

## Performance Notes

- **Training Time**: ~2-3 hours per epoch on NVIDIA GPU (V100/A100)
- **Inference Time**: ~50-100ms per 256×256 image
- **Model Size**: ~84 MB (ResNet50 backbone + ASPP + decoder)
- **Memory Requirement**: ~6-8 GB GPU VRAM for batch size 8

## References

- **DeepLabV3+**: Chen et al., "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation" (ECCV 2018)
- **PyTorch Documentation**: https://pytorch.org/docs/stable/
- **Torchvision Segmentation Models**: https://pytorch.org/vision/stable/models.html#semantic-segmentation

## Contributing

For improvements or bug reports, please open an issue or create a pull request.

## License

This project is provided as-is for educational and research purposes.

---

**Last Updated**: June 2026  
**Main Branch**: DeepLabV3+ Implementation  
**Status**: Active Development
