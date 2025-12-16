"""
Evaluation and Analysis Script
Comprehensive evaluation of trained models with visualizations

Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
import json
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.config import *
from src.modules.module1_preprocessing import ImagePreprocessor
from src.modules.module2_classical_ml import FeatureExtractor, ClassicalMLClassifier
from src.modules.module3_deep_learning import DeepLearningModel, ChestXrayDataset
import torch
from torch.utils.data import DataLoader


def load_test_data(dataset_dir, classes):
    """Load test dataset paths and labels"""
    image_paths = []
    labels = []
    
    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(dataset_dir, class_name)
        if os.path.exists(class_dir):
            for img_file in os.listdir(class_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(class_dir, img_file))
                    labels.append(class_idx)
    
    return np.array(image_paths), np.array(labels)


def evaluate_classical_model(model_path, test_paths, test_labels):
    """Evaluate classical ML model"""
    print("\n" + "="*60)
    print("EVALUATING CLASSICAL ML MODEL")
    print("="*60 + "\n")
    
    # Load model
    classifier = ClassicalMLClassifier(model_type='svm')
    classifier.load_model(model_path)
    
    # Extract features
    preprocessor = ImagePreprocessor(target_size=IMG_SIZE[:2])
    feature_extractor = FeatureExtractor()
    
    print("Extracting features from test set...")
    features_list = []
    valid_labels = []
    
    for img_path, label in tqdm(zip(test_paths, test_labels), total=len(test_paths)):
        try:
            processed = preprocessor.preprocess_pipeline(img_path)
            features = feature_extractor.extract_all_features(processed)
            features_list.append(features)
            valid_labels.append(label)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    X_test = np.array(features_list)
    y_test = np.array(valid_labels)
    
    # Predictions
    print("\nMaking predictions...")
    y_pred = classifier.predict(X_test)
    y_probs = classifier.predict_proba(X_test)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }
    
    print("\n--- Results ---")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    
    # Detailed report
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=CLASSES))
    
    return metrics, y_test, y_pred, y_probs


def evaluate_deep_model(model_path, test_paths, test_labels, model_name='densenet121'):
    """Evaluate deep learning model"""
    print("\n" + "="*60)
    print(f"EVALUATING DEEP LEARNING MODEL: {model_name.upper()}")
    print("="*60 + "\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = DeepLearningModel(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        pretrained=False,
        device=device
    )
    model.load_checkpoint(model_path)
    
    # Create dataset and loader
    test_dataset = ChestXrayDataset(test_paths, test_labels, transform=model.test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # Predictions
    print("Making predictions...")
    y_pred, y_test, y_probs = model.predict_batch(test_loader)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }
    
    print("\n--- Results ---")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    
    # Detailed report
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=CLASSES))
    
    return metrics, y_test, y_pred, y_probs


def plot_confusion_matrices(results_dict, save_path=None):
    """Plot confusion matrices for all models"""
    num_models = len(results_dict)
    fig, axes = plt.subplots(1, num_models, figsize=(8*num_models, 6))
    
    if num_models == 1:
        axes = [axes]
    
    for idx, (model_name, data) in enumerate(results_dict.items()):
        y_test = data['y_test']
        y_pred = data['y_pred']
        
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=CLASSES, yticklabels=CLASSES,
                   ax=axes[idx])
        axes[idx].set_title(f'{model_name}\nAccuracy: {data["metrics"]["accuracy"]:.4f}')
        axes[idx].set_ylabel('True Label')
        axes[idx].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrices saved to {save_path}")
    
    return fig


def plot_roc_curves(results_dict, save_path=None):
    """Plot ROC curves for all models"""
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(8*NUM_CLASSES, 6))
    
    if NUM_CLASSES == 1:
        axes = [axes]
    
    for class_idx, class_name in enumerate(CLASSES):
        for model_name, data in results_dict.items():
            y_test = data['y_test']
            y_probs = data['y_probs']
            
            # Binarize labels
            y_test_bin = label_binarize(y_test, classes=range(NUM_CLASSES))
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(y_test_bin[:, class_idx], y_probs[:, class_idx])
            roc_auc = auc(fpr, tpr)
            
            axes[class_idx].plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')
        
        axes[class_idx].plot([0, 1], [0, 1], 'k--', label='Random')
        axes[class_idx].set_xlabel('False Positive Rate')
        axes[class_idx].set_ylabel('True Positive Rate')
        axes[class_idx].set_title(f'ROC Curve - {class_name}')
        axes[class_idx].legend()
        axes[class_idx].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curves saved to {save_path}")
    
    return fig


def plot_metrics_comparison(results_dict, save_path=None):
    """Plot comparative bar chart of metrics"""
    metrics_names = ['accuracy', 'precision', 'recall', 'f1_score']
    models = list(results_dict.keys())
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(models))
    width = 0.2
    
    for i, metric in enumerate(metrics_names):
        values = [results_dict[model]['metrics'][metric] for model in models]
        ax.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Metrics comparison saved to {save_path}")
    
    return fig


def generate_evaluation_report():
    """Generate comprehensive evaluation report"""
    print("\n" + "="*60)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*60 + "\n")
    
    # Load test data
    print("Loading test dataset...")
    test_paths, test_labels = load_test_data(TEST_DIR, CLASSES)
    print(f"Loaded {len(test_paths)} test images")
    
    results = {}
    
    # Evaluate classical model
    classical_model_path = os.path.join(MODELS_DIR, 'classical_svm_model.pkl')
    if os.path.exists(classical_model_path):
        try:
            metrics, y_test, y_pred, y_probs = evaluate_classical_model(
                classical_model_path, test_paths, test_labels
            )
            results['Classical (SVM)'] = {
                'metrics': metrics,
                'y_test': y_test,
                'y_pred': y_pred,
                'y_probs': y_probs
            }
        except Exception as e:
            print(f"Error evaluating classical model: {e}")
    
    # Evaluate deep learning models
    for model_name in ['densenet121', 'resnet50', 'efficientnet_b0']:
        model_path = os.path.join(MODELS_DIR, f'{model_name}_best.pth')
        if os.path.exists(model_path):
            try:
                metrics, y_test, y_pred, y_probs = evaluate_deep_model(
                    model_path, test_paths, test_labels, model_name
                )
                results[model_name.upper()] = {
                    'metrics': metrics,
                    'y_test': y_test,
                    'y_pred': y_pred,
                    'y_probs': y_probs
                }
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
    
    if not results:
        print("No trained models found!")
        return
    
    # Generate visualizations
    print("\n--- Generating Visualizations ---")
    
    # Confusion matrices
    cm_path = os.path.join(RESULTS_DIR, 'evaluation_confusion_matrices.png')
    plot_confusion_matrices(results, save_path=cm_path)
    
    # ROC curves
    roc_path = os.path.join(RESULTS_DIR, 'evaluation_roc_curves.png')
    plot_roc_curves(results, save_path=roc_path)
    
    # Metrics comparison
    comp_path = os.path.join(RESULTS_DIR, 'evaluation_comparison.png')
    plot_metrics_comparison(results, save_path=comp_path)
    
    # Save summary report
    summary = {}
    for model_name, data in results.items():
        summary[model_name] = data['metrics']
    
    summary_path = os.path.join(RESULTS_DIR, 'evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"\nSummary saved to {summary_path}")
    
    # Print final comparison
    print("\n" + "="*60)
    print("FINAL COMPARISON")
    print("="*60 + "\n")
    
    for model_name, data in results.items():
        print(f"{model_name}:")
        print(f"  Accuracy:  {data['metrics']['accuracy']:.4f}")
        print(f"  Precision: {data['metrics']['precision']:.4f}")
        print(f"  Recall:    {data['metrics']['recall']:.4f}")
        print(f"  F1-Score:  {data['metrics']['f1_score']:.4f}")
        print()
    
    print("Evaluation complete!")


if __name__ == "__main__":
    generate_evaluation_report()
