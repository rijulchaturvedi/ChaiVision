# %% [markdown]
# # Chai Vision - Model Training
# 
# Train a MobileNetV2 classifier on your labeled chai images.
# 
# **Folder structure expected:**
# ```
# data/
# ├── water_raw/
# ├── tea_leaves_added/
# ├── early_boil/
# ├── milk_added/
# ├── light_brew/
# ├── perfect/
# └── over_brewed/
# ```

# %% [markdown]
# ## 1. Install Dependencies
# Run this cell once, then restart kernel if needed.

# %%
# !pip install torch torchvision coremltools pillow

# %% [markdown]
# ## 2. Imports and Config

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from pathlib import Path
import json

# CONFIG - Update this path to your data folder
DATA_DIR = Path("data")  # Update this to your data folder path
OUTPUT_DIR = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)

# Training params
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2

# Class names (must match folder names)
CLASS_NAMES = [
    "water_raw",
    "tea_leaves_added", 
    "early_boil",
    "milk_added",
    "light_brew",
    "perfect",
    "over_brewed"
]

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# %% [markdown]
# ## 3. Data Loading

# %%
# Transforms
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load dataset
full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transforms)

# Check class mapping matches expected
print(f"Found classes: {full_dataset.classes}")
print(f"Class to index: {full_dataset.class_to_idx}")
print(f"Total images: {len(full_dataset)}")

# Count per class
class_counts = {}
for _, label in full_dataset.samples:
    class_name = full_dataset.classes[label]
    class_counts[class_name] = class_counts.get(class_name, 0) + 1
print(f"\nSamples per class:")
for name, count in class_counts.items():
    print(f"  {name}: {count}")

# %% [markdown]
# ## 4. Train/Val Split

# %%
# Split dataset
val_size = int(len(full_dataset) * VAL_SPLIT)
train_size = len(full_dataset) - val_size

train_dataset, val_dataset = random_split(
    full_dataset, 
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# Apply different transforms to validation set
val_dataset.dataset.transform = val_transforms

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train size: {len(train_dataset)}")
print(f"Val size: {len(val_dataset)}")

# %% [markdown]
# ## 5. Class Weights (Handle Imbalance)

# %%
# Calculate class weights - inverse frequency
total_samples = sum(class_counts.values())
num_classes = len(CLASS_NAMES)

weights = []
for class_name in full_dataset.classes:
    count = class_counts.get(class_name, 1)
    weight = total_samples / (num_classes * count)
    weights.append(weight)

class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
print(f"Class weights: {dict(zip(full_dataset.classes, weights))}")

# %% [markdown]
# ## 6. Model Setup

# %%
# Load pretrained MobileNetV2
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

# Freeze early layers (keep pretrained features)
for param in model.features[:-3].parameters():
    param.requires_grad = False

# Replace classifier head
model.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(1280, num_classes)
)

model = model.to(device)

# Count trainable parameters
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

# %% [markdown]
# ## 7. Training Loop

# %%
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

# Training history
history = {
    "train_loss": [],
    "val_loss": [],
    "val_acc": [],
    "lr": []
}

best_val_acc = 0.0
patience_counter = 0
PATIENCE = 5

for epoch in range(EPOCHS):
    # Training phase
    model.train()
    train_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    val_loss /= len(val_loader)
    val_acc = correct / total
    
    # Update scheduler
    scheduler.step(val_acc)
    current_lr = optimizer.param_groups[0]['lr']
    
    # Save history
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["lr"].append(current_lr)
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1%} | LR: {current_lr:.6f}")
    
    # Early stopping check
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        # Save best model
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'class_names': full_dataset.classes
        }, OUTPUT_DIR / "chai_model_best.pth")
        print(f"  ✓ Saved best model (acc: {val_acc:.1%})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

print(f"\nBest validation accuracy: {best_val_acc:.1%}")

# %% [markdown]
# ## 8. Plot Training History

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(history["train_loss"], label="Train")
axes[0].plot(history["val_loss"], label="Val")
axes[0].set_title("Loss")
axes[0].legend()

axes[1].plot(history["val_acc"])
axes[1].set_title("Validation Accuracy")
axes[1].set_ylim(0, 1)

axes[2].plot(history["lr"])
axes[2].set_title("Learning Rate")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Confusion Matrix

# %%
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load best model
checkpoint = torch.load(OUTPUT_DIR / "chai_model_best.pth", weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(cm, display_labels=full_dataset.classes)
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 10. Export to CoreML

# %%
import coremltools as ct

# Load best model
checkpoint = torch.load(OUTPUT_DIR / "chai_model_best.pth", weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
model = model.to("cpu")

# Trace model
example_input = torch.rand(1, 3, 224, 224)
traced_model = torch.jit.trace(model, example_input)

# Convert to CoreML
mlmodel = ct.convert(
    traced_model,
    inputs=[ct.ImageType(
        name="image",
        shape=(1, 3, 224, 224),
        scale=1/255.0,
        bias=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        color_layout="RGB"
    )],
    outputs=[ct.TensorType(name="classLabelProbs")],
    classifier_config=ct.ClassifierConfig(checkpoint['class_names']),
    minimum_deployment_target=ct.target.iOS16
)

# Set metadata
mlmodel.author = "Chai Vision"
mlmodel.short_description = "Classifies chai brew stages from camera images"
mlmodel.version = "1.0"

# Save
coreml_path = OUTPUT_DIR / "ChaiClassifier.mlpackage"
mlmodel.save(coreml_path)
print(f"\n✓ CoreML model saved to: {coreml_path}")

# %% [markdown]
# ## 11. Test Single Image (Optional)

# %%
from PIL import Image

def predict_image(image_path):
    """Test prediction on a single image"""
    img = Image.open(image_path).convert("RGB")
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        
    for i, (name, prob) in enumerate(zip(full_dataset.classes, probs)):
        print(f"{name}: {prob:.1%}")
    
    pred_idx = probs.argmax().item()
    print(f"\nPrediction: {full_dataset.classes[pred_idx]} ({probs[pred_idx]:.1%})")

# Uncomment and update path to test:
# predict_image("path/to/test/image.jpg")

# %% [markdown]
# ## Done!
# 
# Your CoreML model is at `models/ChaiClassifier.mlpackage`
# 
# Drag it into your Xcode project to use in the iOS app.
