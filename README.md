# ResNet-18 CIFAR-100 Training

A complete PyTorch implementation for training and evaluating ResNet-18 on the CIFAR-100 dataset.

![ResNet Training Results](Figure_1.png)
*Figure 1: The ResNet Training Results.*

## 📁 Project Structure

```
resnet-cifar100/
├── main.py          # Complete all-in-one training script
├── train.py         # Modular training script (with resume functionality)
├── evaluate.py      # Standalone evaluation script
├── model.py         # ResNet model definition
├── Figure_1.png     # Training Results
└── README.md        # README
```

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Option 1: All-in-One Training (main.py)

```bash
# Basic training (30 epochs)
python main.py

# Custom number of epochs
python main.py --epochs 50

# Custom batch size
python main.py --batch-size 64
```

### Option 2: Modular Training (train.py + evaluate.py)

```bash
# Train the model
python train.py --epochs 30

# Resume training from checkpoint
python train.py --resume checkpoint.pth --epochs 50

# Evaluate a trained model
python evaluate.py --checkpoint resnet18_cifar100_best.pth
```

## 📊 Results

Typical performance after 30 epochs:
- **Test Accuracy**: ~73-75%
- **Training Time**: ~20 minutes (on GPU)
- **Best Model**: Saved as `resnet18_cifar100_best.pth`

## 🎯 Usage Examples

### Training Examples

```bash
# Quick training (30 epochs)
python main.py

# Extended training with custom parameters
python main.py --epochs 100 --batch-size 256 --lr 0.05

# Modular training approach
python train.py --epochs 30 --batch-size 128
```

### Evaluation Examples

```bash
# Evaluate the best model
python evaluate.py --checkpoint resnet18_cifar100_best.pth

# Evaluate with different batch size
python evaluate.py --checkpoint resnet18_cifar100_best.pth --batch-size 64
```

### Resume Training

```bash
# Continue training from the final checkpoint
python train.py --resume resnet18_cifar100_final.pth --epochs 60

# Continue training from specific epoch checkpoint
python train.py --resume checkpoint_epoch_20.pth --epochs 40
```

## ⚙️ Command Line Arguments

### main.py / train.py
- `--epochs`: Number of training epochs (default: 30)
- `--batch-size`: Batch size (default: 128)
- `--lr`: Learning rate (default: 0.1)
- `--resume`: Path to checkpoint to resume training

### evaluate.py
- `--checkpoint`: Path to model checkpoint (required)
- `--batch-size`: Batch size for evaluation (default: 128)

## 🧠 How ResNet Works

The key innovation of ResNet is the **skip connection** (shown in the diagram above). Traditional networks struggle to learn identity mappings as they get deeper. ResNet solves this by:

1. **Learning Residuals**: Instead of learning H(x), the network learns F(x) = H(x) - x
2. **Identity Shortcuts**: The input x is added directly to the output via skip connections
3. **Easy Optimization**: If the identity mapping is optimal, the network can simply set F(x) = 0

This enables training of much deeper networks without the degradation problem.

## 📋 Features

### main.py
- Complete training pipeline
- Automatic dataset download
- Progress logging
- Model checkpointing
- Learning rate scheduling
- Best model saving

### train.py
- Modular training script
- Resume training capability
- Flexible hyperparameters
- Checkpoint management

### evaluate.py
- Standalone model evaluation
- Accuracy and loss metrics
- Class-wise accuracy analysis
- Batch size configuration

### model.py
- Clean ResNet-18 implementation
- BasicBlock and Bottleneck architectures
- CIFAR-100 optimized modifications
- Easy model instantiation


## 🛠️ Technical Details

- **Framework**: PyTorch 1.9+
- **Dataset**: CIFAR-100 (100 classes, 32x32 images)
- **Optimizer**: SGD with momentum (0.9)
- **LR Schedule**: Multi-step (×0.1 at epochs 15, 25)
- **Data Augmentation**: Random crops + horizontal flips
- **Architecture**: ResNet-18 with skip connections as shown in diagram


## 📈 Performance Tips

1. **For better accuracy**: Train for more epochs (100+)
2. **Faster training**: Increase batch size (256-512)
3. **Memory efficient**: Use smaller batch size (64-128)
4. **Fine-tuning**: Adjust learning rate for your needs


## 🗂️ Output Files

- `resnet18_cifar100_best.pth` - Best model weights

- `resnet18_cifar100_final.pth` - Final model weights

- `checkpoint_epoch_*.pth` - Periodic checkpoints

- `training_results.png` - Loss/accuracy plots (main.py)

## ❓ Common Issues

1. **CUDA out of memory**: Reduce batch size
2. **Slow training**: Use GPU if available
3. **Checkpoint not found**: Run training first
4. **Dataset download issues**: Check internet connection

## 📝 License

MIT License - Feel free to use this code for your projects!

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

---

**Note**: The first run will download the CIFAR-100 dataset (~160MB) automatically. The ResNet architecture uses skip connections as shown in the diagram to enable deep network training.
