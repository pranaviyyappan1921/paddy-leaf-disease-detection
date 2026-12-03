import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import os
import time
import copy

# Configuration
DATA_DIR = "new_images"
# NOTE: EfficientNetV2 uses a bit more memory than MobileNet. 
# If your RTX 3050 crashes with an "Out of Memory" error, change this 32 to 16.
BATCH_SIZE = 32 
NUM_EPOCHS = 25  
LEARNING_RATE = 0.001
NUM_CLASSES = 10 

def train_model():
    # 1. Force Device (Updated for NVIDIA CUDA)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using NVIDIA GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("NVIDIA GPU not found. Using CPU.")
    
    print(f"Using Device: {device}")

    # 2. Data Transforms (Enhanced)
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 3. Load Data
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: '{DATA_DIR}' not found! Please make sure the folder exists in the same directory as this script.")
        return

    train_full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms['train'])
    val_full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms['val'])
    
    print(f"Total images found: {len(train_full_dataset)}")
    if len(train_full_dataset) < 20000:
        print("WARNING: Dataset is smaller than 30k.")

    full_size = len(train_full_dataset)
    train_size = int(0.8 * full_size)
    val_size = full_size - train_size
    
    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = torch.utils.data.random_split(range(full_size), [train_size, val_size], generator=generator)
    
    train_dataset = torch.utils.data.Subset(train_full_dataset, train_indices.indices)
    val_dataset = torch.utils.data.Subset(val_full_dataset, val_indices.indices)
    
    dataloaders = {
        'train': torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4),
        'val': torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    }
    
    dataset_sizes = {'train': train_size, 'val': val_size}
    print(f"Training on {train_size} images, Validating on {val_size} images")

    # 4. Load EfficientNetV2-Small
    print("Loading EfficientNetV2-Small...")
    model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
    
    # Smart Freeze for EfficientNet: 
    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False
        
    # Unfreeze the very last feature blocks to allow fine-tuning on your specific images
    for param in model.features[-2:].parameters():
        param.requires_grad = True
    print("Fine-tuning enabled: Unfrozen final feature blocks of EfficientNetV2.")

    # Replace Classifier Head
    # EfficientNet stores its final linear layer at index 1 of the classifier block
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, NUM_CLASSES)
    model = model.to(device)

    # 5. Define Optimizer & Loss
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0005)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.1)

    # Mixed Precision Scaler for NVIDIA GPUs
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    if use_amp:
        print("Enabling Mixed Precision (FP16) on CUDA")

    # 6. Training Loop
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    
    early_stopping_patience = 5
    early_stopping_counter = 0
    best_loss = float('inf')

    print("Starting training...")
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f'Epoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for i, (inputs, labels) in enumerate(dataloaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    if use_amp and phase == 'train':
                         with torch.amp.autocast('cuda'):
                            outputs = model(inputs)
                            loss = criterion(outputs, labels)
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        if use_amp:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                if i % 10 == 0:
                    print(f'\rBatch {i}/{len(dataloaders[phase])}, Loss: {loss.item():.4f}', end='')

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = float(running_corrects) / dataset_sizes[phase]

            print(f'\r{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}     ')

            # Deep Copy Best Model
            if phase == 'val':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    # Save with a new name so you don't overwrite your ResNet/MobileNet saves!
                    torch.save(model.state_dict(), 'best_plant_model_efficientnet.pth')
                
                # Early Stopping Logic
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    early_stopping_counter = 0
                else:
                    early_stopping_counter += 1
                    print(f"EarlyStopping counter: {early_stopping_counter} out of {early_stopping_patience}")
                    if early_stopping_counter >= early_stopping_patience:
                        print("Early stopping triggered.")
                        model.load_state_dict(best_model_wts)
                        return 

                scheduler.step(epoch_loss)

    time_elapsed = time.time() - start_time
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best Val Acc: {best_acc:4f}')

if __name__ == '__main__':
    train_model()