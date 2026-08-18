"""
CNN Fine-Tuning Module
======================
Fine-tunes a PyTorch MobileNetV2 directly on the posture images.
This skips pose skeleton landmarks entirely and forces the model 
to look at the raw RGB pixels, gaining the ability to "see" phones, laptops, 
bicycles, and faces.
"""

import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, models, transforms

# ── Config ───────────────────────────────────────────────────────────
DATA_DIR = "datasets/human_data"
NUM_EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = "cnn_model_finetuned.pth"
CLASSES_SAVE_PATH = "cnn_classes.txt"

def train_model():
    print("=" * 60)
    print("  PyTorch CNN Fine-Tuning (MobileNetV2)")
    print("=" * 60)
    
    # ── Device Setup ─────────────────────────────────────────────────
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("  ✓ Hardware Acceleration: MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("  ✓ Hardware Acceleration: CUDA (Nvidia GPU)")
    else:
        device = torch.device("cpu")
        print("  ✓ Hardware Acceleration: CPU")
        
    # ── Data Loading & Augmentation ──────────────────────────────────
    print("\n  Loading dataset...")
    
    data_transforms = {
        'train_data': transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test_data': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {
        x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
        for x in ['train_data', 'test_data']
    }
    
    dataloaders = {
        x: torch.utils.data.DataLoader(image_datasets[x], batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=2)
        for x in ['train_data', 'test_data']
    }
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train_data', 'test_data']}
    class_names = image_datasets['train_data'].classes
    num_classes = len(class_names)
    
    print(f"  ✓ Train size: {dataset_sizes['train_data']}")
    print(f"  ✓ Test size:  {dataset_sizes['test_data']}")
    print(f"  ✓ Classes ({num_classes}): {class_names}")

    # Save class names for inference
    with open(CLASSES_SAVE_PATH, 'w') as f:
        f.write('\n'.join(class_names))

    # ── Model Setup ──────────────────────────────────────────────────
    print("\n  Initializing MobileNetV2...")
    model = models.mobilenet_v2(weights='IMAGENET1K_V1')
    
    # Freeze the feature extractor layers (optional, unfreezing the last few is better)
    for param in model.features.parameters():
        param.requires_grad = False
        
    # Unfreeze the last 4 layers of features
    for param in model.features[-4:].parameters():
        param.requires_grad = True

    # Replace the classifier head
    num_ftrs = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_ftrs, num_classes)
    )

    model = model.to(device)

    # Emphasize specific classes to increase their accuracy
    class_weights = [1.0] * num_classes
    for priority_class in ['calling', 'clapping', 'sitting']:
        if priority_class in class_names:
            class_weights[class_names.index(priority_class)] = 3.0  # 3x penalty for mistakes
    
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    
    # Optimize only parameters that require gradients
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)

    # ── Training Loop ────────────────────────────────────────────────
    print("\n  Starting Training...")
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f"\n  Epoch {epoch+1}/{NUM_EPOCHS}")
        print("  " + "-" * 20)

        for phase in ['train_data', 'test_data']:
            if phase == 'train_data':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for batch_idx, (inputs, labels) in enumerate(dataloaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # Forward pass
                with torch.set_grad_enabled(phase == 'train_data'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward + optimize
                    if phase == 'train_data':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Print progress for training batch
                if phase == 'train_data' and batch_idx % 20 == 0:
                    prog = batch_idx * len(inputs)
                    total = dataset_sizes[phase]
                    print(f"    Train: [{prog:5d}/{total:5d}] Loss: {loss.item():.4f}")

            if phase == 'train_data':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = float(running_corrects) / dataset_sizes[phase]

            print(f"  > {phase.upper()} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc*100:.2f}%")

            # deep copy the model
            if phase == 'test_data' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                
                # Save checkpoint immediately
                torch.save(model.state_dict(), MODEL_SAVE_PATH)

    time_elapsed = time.time() - since
    print("\n" + "=" * 60)
    print(f"  Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"  🏆 Best Test Accuracy: {best_acc*100:.2f}%")
    print(f"  Saved to: {MODEL_SAVE_PATH}")
    print("=" * 60)


if __name__ == '__main__':
    # Fix for macOS multiprocessing bug
    import multiprocessing
    multiprocessing.set_start_method('fork')
    train_model()
