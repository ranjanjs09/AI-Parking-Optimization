import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
import os
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

def main():
    # Configuration
    DATASET_PATH = "/Users/ranjanjs09/Desktop/AI-Parking-Optimization/kendidatam"
    MODEL_SAVE_PATH = "/Users/ranjanjs09/Desktop/AI-Parking-Optimization/kendidatam_model.pth"
    STATS_SAVE_PATH = "/Users/ranjanjs09/Desktop/AI-Parking-Optimization/kendidatam_training_stats.json"
    EPOCHS = 15
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"🚗 Parking Lot Occupancy Model Training")
    print(f"📊 Dataset: {DATASET_PATH}")
    print(f"💾 Model will be saved to: {MODEL_SAVE_PATH}")
    print(f"📱 Device: {DEVICE}")
    print(f"⚙️  Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}, LR: {LEARNING_RATE}")

    # Data augmentation for training
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Standard transforms for validation/testing
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    print("\n📂 Loading datasets...")
    train_dataset = ImageFolder(os.path.join(DATASET_PATH, "train"), transform=train_transforms)
    val_dataset = ImageFolder(os.path.join(DATASET_PATH, "val"), transform=val_transforms)
    test_dataset = ImageFolder(os.path.join(DATASET_PATH, "test"), transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"✅ Training samples: {len(train_dataset)}")
    print(f"✅ Validation samples: {len(val_dataset)}")
    print(f"✅ Test samples: {len(test_dataset)}")
    print(f"✅ Class names: {train_dataset.classes}")

    # Define model (Custom CNN)
    print("\n🧠 Creating custom CNN model...")

    class ParkingOccupancyNet(nn.Module):
        def __init__(self):
            super(ParkingOccupancyNet, self).__init__()
            self.features = nn.Sequential(
                # Block 1
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Block 2
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Block 3
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Block 4
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Block 5
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                nn.AdaptiveAvgPool2d((1, 1))
            )
            self.classifier = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(128, 2)  # 2 classes: busy, free
            )
        
        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

    model = ParkingOccupancyNet()
    model = model.to(DEVICE)
    print(f"✅ Custom CNN model created and moved to {DEVICE}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # Training history
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "test_loss": None,
        "test_acc": None,
        "best_val_acc": 0,
        "epochs": EPOCHS
    }

    def train_epoch(model, loader, criterion, optimizer, device):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(loader, desc="Training", leave=False)
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            progress_bar.set_postfix({
                'loss': f'{total_loss/(progress_bar.n+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    def validate(model, loader, criterion, device):
        """Validate on a dataset"""
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            progress_bar = tqdm(loader, desc="Validating", leave=False)
            for images, labels in progress_bar:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
                
                progress_bar.set_postfix({
                    'loss': f'{total_loss/(progress_bar.n+1):.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
        
        avg_loss = total_loss / len(loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    # Training loop
    print("\n🎓 Starting training...\n")
    best_val_acc = 0

    for epoch in range(EPOCHS):
        print(f"Epoch [{epoch+1}/{EPOCHS}]")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        scheduler.step()
        
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%\n")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            history["best_val_acc"] = best_val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  ✅ Best model saved! (Val Acc: {val_acc:.2f}%)\n")

    # Evaluate on test set
    print("\n🧪 Evaluating on test set...")
    test_loss, test_acc = validate(model, test_loader, criterion, DEVICE)
    history["test_loss"] = test_loss
    history["test_acc"] = test_acc

    print(f"\n{'='*60}")
    print(f"🎉 TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"Best Validation Accuracy: {history['best_val_acc']:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"{'='*60}\n")

    # Save training stats
    history["timestamp"] = datetime.now().isoformat()
    with open(STATS_SAVE_PATH, 'w') as f:
        json.dump(history, f, indent=2)

    print(f"📊 Training statistics saved to: {STATS_SAVE_PATH}")
    print(f"💾 Model saved to: {MODEL_SAVE_PATH}")


if __name__ == '__main__':
    main()
