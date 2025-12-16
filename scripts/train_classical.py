"""
Training Script for Classical ML Models
Trains and evaluates classical machine learning models on chest X-ray dataset

Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

from src.modules.module2_classical_ml import FeatureExtractor, ClassicalMLClassifier
from src.modules.module1_preprocessing import ImagePreprocessor
from src.utils.config import *
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import joblib
import json
from multiprocessing import Pool, cpu_count
from functools import partial

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def load_dataset(dataset_dir, classes):
    """Load dataset and extract file paths and labels"""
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

    return np.array(image_paths), np.array(labels)


def process_single_image(args):
    """Process a single image and extract features (for parallel processing)"""
    img_path, label = args
    try:
        from src.modules.module1_preprocessing import ImagePreprocessor
        from src.modules.module2_classical_ml import FeatureExtractor
        from src.utils.config import IMG_SIZE

        # Initialize components (each process needs its own)
        preprocessor = ImagePreprocessor(target_size=IMG_SIZE[:2])
        feature_extractor = FeatureExtractor()

        # Preprocess image
        processed_img = preprocessor.preprocess_pipeline(img_path)

        # Extract features
        features = feature_extractor.extract_all_features(processed_img)

        return features, label, None
    except Exception as e:
        return None, None, str(e)


def extract_features_from_dataset(image_paths, labels, preprocessor=None, feature_extractor=None):
    """Extract features from all images in dataset using multiprocessing"""
    features_list = []
    valid_labels = []

    print(f"Extracting features from images using {cpu_count()} CPU cores...")

    # Prepare data for parallel processing
    data = list(zip(image_paths, labels))

    # Use multiprocessing pool
    with Pool(processes=cpu_count()) as pool:
        results = list(tqdm(
            pool.imap(process_single_image, data),
            total=len(data),
            desc="Processing images"
        ))

    # Collect valid results
    errors = 0
    for features, label, error in results:
        if error is None:
            features_list.append(features)
            valid_labels.append(label)
        else:
            errors += 1

    if errors > 0:
        print(f"Warning: {errors} images failed to process")

    return np.array(features_list), np.array(valid_labels)


def train_classical_model(model_type='svm', apply_pca=True, apply_mi=True):
    """Train classical ML model with optimized hyperparameters"""
    print(f"\n{'='*60}")
    print(f"Training Classical ML Model: {model_type.upper()}")
    print(f"{'='*60}\n")

    # Initialize components
    preprocessor = ImagePreprocessor(target_size=IMG_SIZE[:2])
    feature_extractor = FeatureExtractor()

    # Load training data
    print("Loading training dataset...")
    train_paths, train_labels = load_dataset(TRAIN_DIR, CLASSES)
    print(f"Loaded {len(train_paths)} training images")

    # Load test data
    print("Loading test dataset...")
    test_paths, test_labels = load_dataset(TEST_DIR, CLASSES)
    print(f"Loaded {len(test_paths)} test images")

    # Extract features
    print("\n--- Feature Extraction ---")
    X_train, y_train = extract_features_from_dataset(train_paths, train_labels,
                                                     preprocessor, feature_extractor)
    X_test, y_test = extract_features_from_dataset(test_paths, test_labels,
                                                   preprocessor, feature_extractor)

    print(f"\nTraining features shape: {X_train.shape}")
    print(f"Test features shape: {X_test.shape}")

    # Create validation split from training data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    print(f"Train samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    # Train model
    print(f"\n--- Training {model_type.upper()} ---")
    classifier = ClassicalMLClassifier(model_type=model_type)
    classifier.fit(X_train, y_train, apply_pca=apply_pca,
                   n_components=PCA_COMPONENTS)

    # Evaluate on validation set
    print("\n--- Validation Results ---")
    val_metrics = classifier.evaluate(X_val, y_val)
    print(f"Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Precision: {val_metrics['precision']:.4f}")
    print(f"Recall: {val_metrics['recall']:.4f}")
    print(f"F1-Score: {val_metrics['f1_score']:.4f}")

    # Evaluate on test set
    print("\n--- Test Results ---")
    test_metrics = classifier.evaluate(X_test, y_test)
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1-Score: {test_metrics['f1_score']:.4f}")

    # Detailed classification report
    y_pred = classifier.predict(X_test)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    # Plot confusion matrix
    print("\nGenerating confusion matrix...")
    cm_path = os.path.join(RESULTS_DIR, f'confusion_matrix_{model_type}.png')
    classifier.plot_confusion_matrix(
        y_test, y_pred, CLASSES, save_path=cm_path)
    print(f"Saved confusion matrix to {cm_path}")

    # Save model
    model_path = os.path.join(MODELS_DIR, f'classical_{model_type}_model.pkl')
    classifier.save_model(model_path)

    # Save metrics
    metrics_path = os.path.join(RESULTS_DIR, f'metrics_{model_type}.json')
    metrics_to_save = {
        'model_type': model_type,
        'validation': {
            'accuracy': float(val_metrics['accuracy']),
            'precision': float(val_metrics['precision']),
            'recall': float(val_metrics['recall']),
            'f1_score': float(val_metrics['f1_score'])
        },
        'test': {
            'accuracy': float(test_metrics['accuracy']),
            'precision': float(test_metrics['precision']),
            'recall': float(test_metrics['recall']),
            'f1_score': float(test_metrics['f1_score'])
        }
    }

    with open(metrics_path, 'w') as f:
        json.dump(metrics_to_save, f, indent=4)

    print(f"\nMetrics saved to {metrics_path}")
    print(f"\nTraining completed successfully!")

    return classifier, test_metrics


def train_all_classical_models():
    """Train all classical ML models"""
    results = {}

    for model_type in CLASSICAL_MODELS:
        try:
            classifier, metrics = train_classical_model(
                model_type, apply_pca=True)
            results[model_type] = metrics
        except Exception as e:
            print(f"Error training {model_type}: {e}")
            continue

    # Compare results
    print("\n" + "="*60)
    print("COMPARATIVE RESULTS")
    print("="*60 + "\n")

    for model_type, metrics in results.items():
        print(f"{model_type.upper()}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print()

    # Plot comparative results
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
    ax.set_title('Classical ML Models Comparison')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([m.upper() for m in models])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    comparison_path = os.path.join(
        RESULTS_DIR, 'classical_models_comparison.png')
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to {comparison_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        model_type = sys.argv[1]
        if model_type in CLASSICAL_MODELS:
            train_classical_model(model_type)
        elif model_type == 'all':
            train_all_classical_models()
        else:
            print(f"Unknown model type: {model_type}")
            print(f"Available models: {CLASSICAL_MODELS}")
    else:
        # Train all models by default
        train_all_classical_models()
