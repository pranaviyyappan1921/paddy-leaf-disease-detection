import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
import os
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
DATA_DIR = "new_images"
BATCH_SIZE = 32
NUM_CLASSES = 10 

# Map your saved .pth files to the model architectures
# CHANGE THESE FILENAMES IF YOURS ARE DIFFERENT
SAVED_MODELS = {
    "MobileNetV2": "best_plant_model.pth",
    "ResNet50": "best_plant_model_resnet.pth",
    "EfficientNetV2": "best_plant_model_efficientnet.pth",
    "DenseNet121": "best_plant_model_densenet.pth",
    # "ConvNeXt": "best_plant_model_convnext.pth" # Uncomment if you trained this one too
}

def get_model_architecture(model_name, num_classes):
    """Rebuilds the blank architecture so we can load the weights into it."""
    if model_name == "MobileNetV2":
        model = models.mobilenet_v2()
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    elif model_name == "ResNet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "EfficientNetV2":
        model = models.efficientnet_v2_s()
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "DenseNet121":
        model = models.densenet121()
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == "ConvNeXt":
        model = models.convnext_tiny()
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return model

def evaluate_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}\n")

    # We only need the validation transforms
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    if not os.path.exists(DATA_DIR):
        print(f"ERROR: '{DATA_DIR}' not found!")
        return

    # Load only the validation dataset
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=val_transforms)
    class_names = full_dataset.classes
    
    # Recreate the exact same validation split you used during training
    full_size = len(full_dataset)
    train_size = int(0.8 * full_size)
    val_size = full_size - train_size
    
    generator = torch.Generator().manual_seed(42) # Crucial: Keeps the split identical to training!
    _, val_indices = torch.utils.data.random_split(range(full_size), [train_size, val_size], generator=generator)
    
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices.indices)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"Evaluating on {val_size} validation images...\n")
    print("-" * 40)

    # Loop through all your saved models
    for model_name, weights_path in SAVED_MODELS.items():
        if not os.path.exists(weights_path):
            print(f"Skipping {model_name}: Could not find file '{weights_path}'")
            continue
            
        print(f"Evaluating {model_name}...")
        
        # 1. Load the blank architecture
        model = get_model_architecture(model_name, NUM_CLASSES)
        
        # 2. Load your saved weights into it
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        model = model.to(device)
        model.eval()

        all_preds = []
        all_labels = []

        # 3. Run predictions
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # Use mixed precision for speed if on GPU
                if device.type == 'cuda':
                    with torch.amp.autocast('cuda'):
                        outputs = model(inputs)
                else:
                    outputs = model(inputs)
                    
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 4. Print Classification Report
        print(f"\nClassification Report for {model_name}:")
        print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

        # 5. Generate and Save Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted Label', fontweight='bold')
        plt.ylabel('Actual Label', fontweight='bold')
        plt.title(f'{model_name} Confusion Matrix', fontweight='bold', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save image
        save_name = f'confusion_matrix_{model_name.lower()}.png'
        plt.savefig(save_name, dpi=300)
        plt.close() # Close the plot so they don't overlap
        print(f"Saved -> {save_name}\n")
        print("-" * 40)

if __name__ == '__main__':
    evaluate_all()