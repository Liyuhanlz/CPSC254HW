import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class CNN(nn.Module):
    """
    Simple CNN for MNIST-like (1x28x28) input.
    Architecture (students may improve):
      - conv1 -> bn -> relu -> pool
      - conv2 -> bn -> relu -> pool
      - conv3 -> bn -> relu -> pool
      - fc1 -> relu -> dropout -> fc2
      - log_softmax output
    """
    def __init__(self):
        """
        Construct layers used by the network.
        Students can modify channels, kernel sizes, dropout, etc.
        """
        super().__init__()
        # Improved architecture: 3 conv blocks (3x3 kernels, more filters, BatchNorm)
        # 28x28 -> pool -> 14x14 -> pool -> 7x7 -> pool -> 3x3
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.4)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): input tensor shape (B,1,28,28)

        Returns:
            torch.Tensor: log-probabilities shape (B,10)
        """
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def set_seed(seed=42):
    """
    Set RNG seeds for python, numpy and torch to improve reproducibility.
    Students should call this at the start of training/evaluation.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    """
    Train `model` for a single epoch over `loader`.

    Args:
        model (nn.Module): model to train
        loader (DataLoader): training data loader
        optimizer (torch.optim.Optimizer): optimizer
        criterion: loss function (e.g., nn.CrossEntropyLoss())
        device: torch device

    Returns:
        float: epoch average loss
    """
    model.train()
    running_loss = 0.0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        running_loss += loss.item() * imgs.size(0)
    return running_loss / max(1, len(loader.dataset))


def evaluate(model, loader, device):
    """
    Evaluate model accuracy (fraction correct) on given loader.

    Args:
        model (nn.Module): model in eval mode
        loader (DataLoader): dataset to evaluate on
        device: torch device

    Returns:
        float: accuracy in [0.0, 1.0]
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    # Prevent division by zero
    return float(correct / total) if total > 0 else 0.0


def main(args):
    """
    Main entrypoint for training a CNN on MNIST.
    This skeleton sets up datasets, dataloaders, model, loss and optimizer.
    Trains the improved CNN and saves the best weights to improved_digit_cnn.pth.
    """
    # Device selection logic — required by unit tests to be present in source.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    set_seed(args.seed)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # students may adjust num_workers for performance; keep 0 for portability
    num_workers = 0
    # Light augmentation (small rotations/shifts/scales) so the model generalizes to
    # real handwriting that is not perfectly centered like MNIST.
    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST(root='.', train=True, download=True, transform=train_transform)
    test_ds  = datasets.MNIST(root='.', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False)

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Decay the learning rate smoothly to fine-tune in later epochs
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr * 3,
                                              epochs=args.epochs, steps_per_epoch=len(train_loader))

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scheduler)
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch:02d}  Train loss: {loss:.4f}  Test Acc: {acc*100:.4f}%")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.out)
            print(f"  Saved new best model to {args.out}")

    print(f"Best Test Accuracy during run: {best_acc*100:.4f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="MNIST training script (clean version)")
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default='improved_digit_cnn.pth')
    args = parser.parse_args()
    main(args)
