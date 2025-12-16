"""
Module 3: Deep Learning Models with Explainability
Advanced vision: CNN architectures, transfer learning, and Grad-CAM visualization

Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import models, transforms
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import os
from tqdm import tqdm


class LightweightCNN(nn.Module):
    """
    Custom lightweight CNN architecture for chest X-ray classification
    Proposal Module 3 requirement: "Implement and fine-tune DenseNet121, ResNet50, and a custom lightweight CNN"
    """

    def __init__(self, num_classes=3):
        super(LightweightCNN, self).__init__()

        # Convolutional layers with batch normalization
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)

        # Global average pooling to reduce parameters
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully connected layers
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Conv block 1: 224x224 -> 112x112
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 2: 112x112 -> 56x56
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 3: 56x56 -> 28x28
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 4: 28x28 -> 14x14
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.pool(x)

        # Global average pooling: 14x14 -> 1x1
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class ChestXrayDataset(Dataset):
    """Custom Dataset for Chest X-ray images"""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


class DeepLearningModel:
    """
    Deep learning model wrapper for chest X-ray classification
    Supports multiple architectures with transfer learning
    """

    def __init__(self, model_name='densenet121', num_classes=3, pretrained=True, device=None):
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = device if device else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        # Create model
        self.model = self._create_model(model_name, num_classes, pretrained)
        self.model = self.model.to(self.device)

        # Define transforms
        # Proposal Module 3 requirement: "Apply rotation, zoom, brightness adjustment, and elastic transformations"
        self.train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),  # Reduced for speed
            transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Simplified
            transforms.RandomAffine(degrees=0, translate=(
                0.1, 0.1), scale=(0.9, 1.1)),  # Reduced
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # Training components
        # Label smoothing for better generalization in medical imaging
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = None
        self.scheduler = None
        self.history = {'train_loss': [], 'train_acc': [],
                        'val_loss': [], 'val_acc': []}

        # Initialize mixed precision training attributes
        self.use_amp = False
        self.scaler = None
        self.max_grad_norm = 1.0

    def _create_model(self, model_name, num_classes, pretrained):
        """Create model architecture"""
        if model_name == 'densenet121':
            weights = 'DEFAULT' if pretrained else None
            model = models.densenet121(weights=weights)
            num_ftrs = model.classifier.in_features
            model.classifier = nn.Linear(num_ftrs, num_classes)

        elif model_name == 'resnet50':
            weights = 'DEFAULT' if pretrained else None
            model = models.resnet50(weights=weights)
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)

        elif model_name == 'efficientnet_b0':
            weights = 'DEFAULT' if pretrained else None
            model = models.efficientnet_b0(weights=weights)
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)

        elif model_name == 'vgg16':
            weights = 'DEFAULT' if pretrained else None
            model = models.vgg16(weights=weights)
            num_ftrs = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(num_ftrs, num_classes)

        elif model_name == 'lightweight_cnn':
            # Custom lightweight CNN (Proposal Module 3 requirement)
            model = LightweightCNN(num_classes=num_classes)

        else:
            raise ValueError(f"Unknown model: {model_name}")

        return model

    def setup_training(self, learning_rate=0.002, weight_decay=1e-4, use_amp=True):
        """Setup optimizer, scheduler, and mixed precision training with maximum speed"""
        # Use SGD with momentum for faster convergence on large batches
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
            nesterov=True  # Nesterov momentum for better convergence
        )

        # OneCycleLR for fastest convergence (better than CosineAnnealing for speed)
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=learning_rate * 10,  # Peak at 10x initial LR
            epochs=50,  # Will be overridden by fit()
            steps_per_epoch=1,  # Will be set properly in fit()
            pct_start=0.3,  # 30% warmup
            anneal_strategy='cos',
            div_factor=25,  # Start at max_lr/25
            final_div_factor=10000  # End at max_lr/10000
        )

        # Gradient clipping value for stable training
        self.max_grad_norm = 1.0

        # Mixed precision training for faster GPU computation
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        if self.use_amp:
            print("✓ Using mixed precision training (AMP) for maximum speed")
        print("✓ Using SGD with Nesterov momentum for fast convergence")
        print("✓ Using OneCycleLR scheduler for optimal learning rate")

    def train_epoch(self, train_loader, accumulation_steps=1):
        """Train for one epoch with mixed precision and gradient accumulation"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        # Zero gradients at start
        self.optimizer.zero_grad()

        pbar = tqdm(train_loader, desc='Training', ncols=100)
        for batch_idx, (images, labels) in enumerate(pbar):
            # Non-blocking transfer for async GPU operations
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Mixed precision forward pass
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                    loss = loss / accumulation_steps  # Normalize loss for gradient accumulation

                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()

                # Update weights every accumulation_steps
                if (batch_idx + 1) % accumulation_steps == 0:
                    # Gradient clipping for stable training
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm)

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                    # OneCycleLR steps every batch
                    self.scheduler.step()
            else:
                # Standard training without mixed precision
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss = loss / accumulation_steps

                loss.backward()

                if (batch_idx + 1) % accumulation_steps == 0:
                    # Gradient clipping for stable training
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm)

                    self.optimizer.step()
                    self.optimizer.zero_grad()

                    # OneCycleLR steps every batch
                    self.scheduler.step()

            # Statistics
            running_loss += loss.item() * accumulation_steps
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({'loss': running_loss/(batch_idx+1),
                             'acc': 100.*correct/total})

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self, val_loader):
        """Validate the model with optimized data transfers"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validating', ncols=100, leave=False)
            for images, labels in pbar:
                # Non-blocking transfer for async operations
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                # Use AMP for validation too (faster inference)
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                pbar.set_postfix(
                    {'loss': running_loss/(pbar.n+1), 'acc': 100.*correct/total})

        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def fit(self, train_loader, val_loader, epochs=50, early_stopping_patience=10, accumulation_steps=1):
        """Train the model with maximum speed optimizations"""
        best_val_loss = float('inf')
        best_val_acc = 0.0
        patience_counter = 0

        # Update OneCycleLR scheduler with correct steps_per_epoch
        self.scheduler.total_steps = epochs * len(train_loader)
        self.scheduler.step_size_up = int(0.3 * self.scheduler.total_steps)

        print(f"\n{'='*70}")
        print(f"Training Configuration (MAXIMUM SPEED MODE):")
        print(f"  Device: {self.device}")
        print(f"  Mixed Precision: {self.use_amp}")
        print(f"  Gradient Accumulation Steps: {accumulation_steps}")
        print(f"  Early Stopping Patience: {early_stopping_patience}")
        print(f"  Optimizer: SGD with Nesterov momentum")
        print(f"  Scheduler: OneCycleLR (fastest convergence)")
        print(f"{'='*70}\n")

        for epoch in range(epochs):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*70}")

            # Train with gradient accumulation
            train_loss, train_acc = self.train_epoch(
                train_loader, accumulation_steps)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)

            # Validate
            val_loss, val_acc = self.validate(val_loader)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            print(f"\nResults:")
            print(
                f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

            # OneCycleLR steps every batch, not every epoch
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"  Learning Rate: {current_lr:.6f}")

            # Early stopping with best accuracy tracking
            improved = False
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                improved = True
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                improved = True

            if improved:
                patience_counter = 0
                # Save best model
                self.save_checkpoint('best_model.pth')
                print(
                    f"  ✓ Best model saved (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2f}%)")
            else:
                patience_counter += 1
                print(
                    f"  Patience: {patience_counter}/{early_stopping_patience}")
                if patience_counter >= early_stopping_patience:
                    print(f"\n{'='*70}")
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    print(
                        f"Best Val Loss: {best_val_loss:.4f}, Best Val Acc: {best_val_acc:.2f}%")
                    print(f"{'='*70}")
                    break

        # Load best model
        if os.path.exists('best_model.pth'):
            self.load_checkpoint('best_model.pth')

        return self.history
        self.load_checkpoint('best_model.pth')

        return self.history

    def predict(self, image_path):
        """Predict single image with optimized inference"""
        self.model.eval()

        image = Image.open(image_path).convert('RGB')
        image_tensor = self.test_transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Use AMP for faster inference if available
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(image_tensor)
            else:
                outputs = self.model(image_tensor)

            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            predicted_class = outputs.argmax(1).item()

        return predicted_class, probabilities.cpu().numpy()[0]

    def predict_batch(self, test_loader):
        """Predict on batch of images with optimized inference"""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            pbar = tqdm(test_loader, desc='Testing', ncols=100)
            for images, labels in pbar:
                images = images.to(self.device, non_blocking=True)

                # Use AMP for faster inference
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                else:
                    outputs = self.model(images)

                probabilities = torch.nn.functional.softmax(outputs, dim=1)

                all_preds.extend(outputs.argmax(1).cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probabilities.cpu().numpy())

        return np.array(all_preds), np.array(all_labels), np.array(all_probs)

    def save_checkpoint(self, filepath):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'history': self.history,
            'model_name': self.model_name,
            'num_classes': self.num_classes
        }
        torch.save(checkpoint, filepath)

    def load_checkpoint(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if checkpoint['optimizer_state_dict'] and self.optimizer:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        return self

    def load_model(self, filepath):
        """Load model weights (alias for load_checkpoint for convenience)"""
        return self.load_checkpoint(filepath)

    def plot_training_history(self, save_path=None):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Loss plot
        ax1.plot(self.history['train_loss'], label='Train Loss')
        ax1.plot(self.history['val_loss'], label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)

        # Accuracy plot
        ax2.plot(self.history['train_acc'], label='Train Acc')
        ax2.plot(self.history['val_acc'], label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for model explainability
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        # Find target layer
        target_module = self._find_target_layer(self.model, self.target_layer)
        target_module.register_forward_hook(forward_hook)
        target_module.register_full_backward_hook(backward_hook)

    def _find_target_layer(self, model, layer_name):
        """Find target layer by name"""
        for name, module in model.named_modules():
            if name == layer_name:
                return module
        raise ValueError(f"Layer {layer_name} not found")

    def generate_cam(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap"""
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(1).item()

        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()

        # Calculate weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.nn.functional.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / cam.max()

        return cam.squeeze().cpu().numpy()

    def visualize(self, image_path, target_class=None, save_path=None):
        """Visualize Grad-CAM on image"""
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        input_tensor = transform(image).unsqueeze(0)
        input_tensor = input_tensor.to(next(self.model.parameters()).device)

        # Generate CAM
        cam = self.generate_cam(input_tensor, target_class)

        # Resize CAM to image size
        cam_resized = cv2.resize(cam, (224, 224))

        # Convert to heatmap
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Original image
        orig_img = np.array(image.resize((224, 224)))

        # Superimpose
        superimposed = heatmap * 0.4 + orig_img * 0.6
        superimposed = np.uint8(superimposed)

        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(orig_img)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(cam_resized, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')

        axes[2].imshow(superimposed)
        axes[2].set_title('Superimposed')
        axes[2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig, cam_resized


class SaliencyMap:
    """
    Generate saliency maps for model interpretation
    """

    def __init__(self, model):
        self.model = model

    def generate(self, input_tensor, target_class=None):
        """Generate saliency map"""
        input_tensor.requires_grad = True
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(1).item()

        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()

        # Get gradients
        saliency = input_tensor.grad.data.abs()
        saliency = saliency.max(dim=1)[0].squeeze().cpu().numpy()

        # Normalize
        saliency = (saliency - saliency.min()) / \
            (saliency.max() - saliency.min())

        return saliency

    def visualize(self, image_path, target_class=None, save_path=None):
        """Visualize saliency map"""
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        input_tensor = transform(image).unsqueeze(0)
        input_tensor = input_tensor.to(next(self.model.parameters()).device)

        # Generate saliency
        saliency = self.generate(input_tensor, target_class)

        # Original image
        orig_img = np.array(image.resize((224, 224)))

        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        axes[0].imshow(orig_img)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(saliency, cmap='hot')
        axes[1].set_title('Saliency Map')
        axes[1].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig, saliency


if __name__ == "__main__":
    print("Deep Learning Module loaded successfully!")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
