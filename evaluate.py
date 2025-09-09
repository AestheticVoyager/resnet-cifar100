import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import argparse
from model import resnet18


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate ResNet on CIFAR-100')
    parser.add_argument('--checkpoint', type=str,
                        required=True, help='Path to model checkpoint')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for evaluation')
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408),
                             (0.2675, 0.2565, 0.2761))
    ])

    test_dataset = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=test_transform
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Create model and load checkpoint
    model = resnet18(num_classes=100).to(device)
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    print("Model loaded successfully!")

    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    test_loss = running_loss / len(test_loader)
    test_acc = 100. * correct / total

    print('\nEvaluation Results:')
    print(f'Test Loss: {test_loss:.3f}')
    print(f'Test Accuracy: {test_acc:.2f}%')
    print(f'Samples Tested: {total}')

    # Print class-wise accuracy if needed
    print("\nWould you like to see class-wise accuracy? (y/n)")
    if input().lower() == 'y':
        print_class_accuracy(model, test_loader, device)


def print_class_accuracy(model, test_loader, device):
    """Print accuracy for each class"""
    model.eval()
    class_correct = list(0. for i in range(100))
    class_total = list(0. for i in range(100))
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            c = predicted.eq(targets).squeeze()
            for i in range(targets.size(0)):
                label = targets[i].item()
                class_correct[label] += c[i].item()
                class_total[label] += 1

    print('\nClass-wise Accuracy:')
    for i in range(100):
        if class_total[i] > 0:
            print(f'Class {i}: {100 * class_correct[i] / class_total[i]:.2f}%')


if __name__ == '__main__':
    main()
