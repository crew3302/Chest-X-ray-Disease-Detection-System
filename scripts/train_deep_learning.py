"""
Training Script for Deep Learning Models
Trains and evaluates deep learning models on chest X-ray dataset

Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

from src.modules.module3_deep_learning import DeepLearningModel, ChestXrayDataset, GradCAM
from src.utils.config import *
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def load_dataset_paths(dataset_dir, classes):
    """Load dataset file paths and labels"""
    image_paths = []
    labels = []

    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(dataset_dir, class_name)

        if not os.path.exists(class_dir):
            print(f"Warning: Directory {class_dir} not found")
            continue

        for img_file in os.listdir(class_dir):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(class_dir, img_file))
                labels.append(class_idx)

    return image_paths, labels


def train_deep_learning_model(model_name='densenet121', epochs=None, batch_size=None, learning_rate=None, weight_decay=None):
    """Train deep learning model with optimized hyperparameters"""
    # Use config values if not specified
    from src.utils.config import EPOCHS, BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY
    epochs = epochs or EPOCHS
    batch_size = batch_size or BATCH_SIZE
    learning_rate = learning_rate or LEARNING_RATE
    weight_decay = weight_decay or WEIGHT_DECAY
    print(f"\n{'='*60}")
    print(f"Training Deep Learning Model: {model_name.upper()}")
    print(f"{'='*60}\n")

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load dataset paths
    print("\nLoading dataset...")
    train_paths, train_labels = load_dataset_paths(TRAIN_DIR, CLASSES)
    test_paths, test_labels = load_dataset_paths(TEST_DIR, CLASSES)

    print(f"Training images: {len(train_paths)}")
    print(f"Test images: {len(test_paths)}")

    # Split training into train and validation
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_paths, train_labels, test_size=0.2, random_state=42, stratify=train_labels
    )

    print(f"Train samples: {len(train_paths)}")
    print(f"Validation samples: {len(val_paths)}")
    print(f"Test samples: {len(test_paths)}")

    # Create model
    print(f"\nInitializing {model_name} model...")
    model = DeepLearningModel(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        pretrained=True,
        device=device
    )

    # Create datasets
    train_dataset = ChestXrayDataset(
        train_paths, train_labels, transform=model.train_transform)
    val_dataset = ChestXrayDataset(
        val_paths, val_labels, transform=model.test_transform)
    test_dataset = ChestXrayDataset(
        test_paths, test_labels, transform=model.test_transform)

    # Create data loaders with multithreading optimization
    # Use multiple workers for parallel data loading (speeds up training significantly)
    # Optimal workers for multithreading
    num_workers = min(6, os.cpu_count() or 4)
    print(f"Using {num_workers} data loader workers with multithreading")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,  # GPU optimization
        prefetch_factor=3,  # Prefetch batches for speed
        persistent_workers=True if num_workers > 0 else False,  # Keep workers alive
        drop_last=True  # Drop incomplete batch for consistent training
    )
    val_loader = DataLoader(
        val_dataset,
        # Larger batch for validation (no gradients)
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        prefetch_factor=3,
        persistent_workers=True if num_workers > 0 else False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,  # Larger batch for testing
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        prefetch_factor=3,
        persistent_workers=True if num_workers > 0 else False
    )

    # Setup training with optimized parameters for accuracy
    # Gradient accumulation for effective larger batch size
    accumulation_steps = 2 if batch_size >= 32 else 4
    print(f"Using gradient accumulation with {accumulation_steps} steps")
    print(f"Effective batch size: {batch_size * accumulation_steps}")

    model.setup_training(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        use_amp=True if torch.cuda.is_available() else False  # Mixed precision for speed
    )

    # Train model with gradient accumulation
    print("\n--- Starting Optimized Training with Multithreading ---")
    print("Training Optimizations enabled:")
    print(f"  ✓ Multithreaded data loading ({num_workers} workers)")
    print(f"  ✓ Parallel batch prefetching (prefetch_factor: 3)")
    print(f"  ✓ Persistent workers for faster data loading")
    print(f"  ✓ Gradient accumulation ({accumulation_steps} steps)")
    print(
        f"  ✓ Batch size: {batch_size} (effective: {batch_size * accumulation_steps})")
    print(f"  ✓ SGD with Nesterov momentum for fast convergence")
    print(f"  ✓ OneCycleLR scheduler for optimal learning rate")
    if torch.cuda.is_available():
        print("  ✓ GPU acceleration with mixed precision (AMP)")
        print("  ✓ Pin memory enabled for faster GPU transfers")
    else:
        print("  ✓ CPU training mode with multithreading")

    history = model.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        accumulation_steps=accumulation_steps
    )

    # Plot training history
    print("\nGenerating training history plots...")
    history_path = os.path.join(
        RESULTS_DIR, f'training_history_{model_name}.png')
    model.plot_training_history(save_path=history_path)
    print(f"Training history saved to {history_path}")

    # Evaluate on test set
    print("\n--- Test Evaluation ---")
    y_pred, y_test, y_probs = model.predict_batch(test_loader)

    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    # Classification report
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f'Confusion Matrix - {model_name.upper()}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    cm_path = os.path.join(RESULTS_DIR, f'confusion_matrix_{model_name}.png')
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")

    # ROC curves for each class
    try:
        from sklearn.preprocessing import label_binarize
        y_test_bin = label_binarize(y_test, classes=range(NUM_CLASSES))

        plt.figure(figsize=(10, 8))
        for i, class_name in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_probs[:, i])
            auc = roc_auc_score(y_test_bin[:, i], y_probs[:, i])
            plt.plot(fpr, tpr, label=f'{class_name} (AUC = {auc:.3f})')

        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curves - {model_name.upper()}')
        plt.legend()
        plt.grid(alpha=0.3)
        roc_path = os.path.join(RESULTS_DIR, f'roc_curves_{model_name}.png')
        plt.savefig(roc_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"ROC curves saved to {roc_path}")
    except Exception as e:
        print(f"Could not generate ROC curves: {e}")

    # Save model
    model_path = os.path.join(MODELS_DIR, f'{model_name}_best.pth')
    model.save_checkpoint(model_path)
    print(f"\nModel saved to {model_path}")

    # Save metrics
    metrics = {
        'model_name': model_name,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'epochs_trained': len(history['train_loss']),
        'best_val_loss': float(min(history['val_loss'])),
        'best_val_acc': float(max(history['val_acc']))
    }

    metrics_path = os.path.join(RESULTS_DIR, f'metrics_{model_name}.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {metrics_path}")

    print(f"\nTraining completed successfully!")

    return model, metrics


def generate_gradcam_examples(model, test_images, num_examples=5):
    """Generate Grad-CAM visualizations for sample images"""
    print("\n--- Generating Grad-CAM Examples ---")

    # Get target layer name based on model
    if model.model_name in GRADCAM_LAYER_NAMES:
        target_layer = GRADCAM_LAYER_NAMES[model.model_name]
    else:
        print(f"Warning: No Grad-CAM layer defined for {model.model_name}")
        return

    # Initialize Grad-CAM
    try:
        gradcam = GradCAM(model.model, target_layer)
    except Exception as e:
        print(f"Could not initialize Grad-CAM: {e}")
        return

    # Select random test images
    selected_images = np.random.choice(test_images, min(
        num_examples, len(test_images)), replace=False)

    for i, img_path in enumerate(selected_images):
        try:
            # Get prediction
            pred_class, probs = model.predict(img_path)

            # Generate Grad-CAM
            save_path = os.path.join(
                RESULTS_DIR, f'gradcam_example_{i+1}_{model.model_name}.png')
            gradcam.visualize(
                img_path, target_class=pred_class, save_path=save_path)

            print(
                f"Grad-CAM {i+1}: Predicted {CLASSES[pred_class]} (confidence: {probs[pred_class]:.3f})")
            print(f"  Saved to {save_path}")

        except Exception as e:
            print(f"Error generating Grad-CAM for {img_path}: {e}")
            continue


def compare_models():
    """Compare all trained deep learning models"""
    print("\n" + "="*60)
    print("COMPARING DEEP LEARNING MODELS")
    print("="*60 + "\n")

    results = {}

    for model_name in DEEP_LEARNING_MODELS:
        metrics_path = os.path.join(RESULTS_DIR, f'metrics_{model_name}.json')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                results[model_name] = json.load(f)

    if not results:
        print("No trained models found!")
        return

    # Display results
    for model_name, metrics in results.items():
        print(f"{model_name.upper()}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print()

    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 6))

    models = list(results.keys())
    metrics_names = ['accuracy', 'precision', 'recall', 'f1_score']
    x = np.arange(len(models))
    width = 0.2

    for i, metric in enumerate(metrics_names):
        values = [results[model][metric] for model in models]
        ax.bar(x + i*width, values, width, label=metric.capitalize())

    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Deep Learning Models Comparison')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([m.upper() for m in models])
    ax.legend()
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3)

    comparison_path = os.path.join(RESULTS_DIR, 'deep_models_comparison.png')
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to {comparison_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        model_name = sys.argv[1]
        if model_name in DEEP_LEARNING_MODELS:
            trained_model, metrics = train_deep_learning_model(
                model_name=model_name,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE
            )

            # Generate Grad-CAM examples
            test_paths, _ = load_dataset_paths(TEST_DIR, CLASSES)
            if test_paths:
                generate_gradcam_examples(
                    trained_model, test_paths, num_examples=5)

        elif model_name == 'compare':
            compare_models()
        else:
            print(f"Unknown model: {model_name}")
            print(f"Available models: {DEEP_LEARNING_MODELS}")
    else:
        # Train DenseNet by default
        trained_model, metrics = train_deep_learning_model(
            model_name='densenet121',
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE
        )
