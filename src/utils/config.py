"""
Configuration file for Chest X-ray Disease Detection System
Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

import os

# Base directories - pointing to project root (2 levels up from src/utils/)
BASE_DIR = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')
STATIC_DIR = os.path.join(BASE_DIR, 'web', 'static')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'web', 'templates')

# Create directories if they don't exist
for directory in [MODELS_DIR, RESULTS_DIR, UPLOADS_DIR, STATIC_DIR, TEMPLATES_DIR]:
    os.makedirs(directory, exist_ok=True)

# Dataset configuration
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
TEST_DIR = os.path.join(DATASET_DIR, 'test')
CLASSES = ['NORMAL', 'BAC_PNEUMONIA', 'VIR_PNEUMONIA']
NUM_CLASSES = len(CLASSES)

# Image processing parameters
IMG_SIZE = (224, 224)
IMG_CHANNELS = 3
NORMALIZATION_MEAN = [0.485, 0.456, 0.406]
NORMALIZATION_STD = [0.229, 0.224, 0.225]

# Module 1: Preprocessing parameters
NOISE_TYPES = ['gaussian', 'salt_pepper', 'poisson']
FILTER_TYPES = ['median', 'bilateral', 'nlm']
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)

# Module 2: Classical ML parameters (Optimized for medical imaging)
CLASSICAL_FEATURES = {
    'texture': True,  # GLCM, LBP
    'shape': True,    # Hu moments, geometric features
    'statistical': True  # Mean, variance, skewness, kurtosis
}
PCA_COMPONENTS = 100  # Increased from 50 for better feature retention
MI_K_BEST = 150  # Mutual information top features
CLASSICAL_MODELS = ['svm', 'random_forest', 'knn']

# Module 3: Deep Learning parameters (Optimized for accuracy with multithreading)
# Proposal requirement: "Implement and fine-tune DenseNet121, ResNet50, and a custom lightweight CNN"
DEEP_LEARNING_MODELS = ['densenet121', 'lightweight_cnn']
BATCH_SIZE = 32  # Balanced for accuracy and memory
EPOCHS = 30  # More epochs for better accuracy with early stopping
LEARNING_RATE = 0.001  # Optimal LR for convergence
WEIGHT_DECAY = 1e-4  # L2 regularization to prevent overfitting
EARLY_STOPPING_PATIENCE = 7  # More patience for better convergence
LR_SCHEDULER_PATIENCE = 2  # Faster LR reduction
LR_SCHEDULER_FACTOR = 0.5  # Learning rate reduction factor
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

# Data augmentation parameters (Optimized for accuracy)
AUGMENTATION_CONFIG = {
    'rotation_range': 15,  # Better augmentation for accuracy
    'width_shift_range': 0.15,  # More variation
    'height_shift_range': 0.15,  # More variation
    'zoom_range': 0.15,  # Better zoom variation
    'horizontal_flip': True,
    'brightness_range': [0.7, 1.3],  # More contrast variation
    'elastic_alpha': 50.0,  # Better elastic deformation
    'elastic_sigma': 5.0
}

# Explainability parameters
GRADCAM_LAYER_NAMES = {
    'densenet121': 'features.denseblock4',
    'resnet50': 'layer4',
    'efficientnet_b0': 'features.8',
    'vgg16': 'features.28',
    'lightweight_cnn': 'features'
}

# Flask configuration
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = True
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm'}

# Model paths (aligned with training scripts)
CLASSICAL_MODEL_PATH = os.path.join(MODELS_DIR, 'classical_svm_model.pkl')
DEEP_MODEL_PATH = os.path.join(MODELS_DIR, 'densenet121_best.pth')
FEATURE_SCALER_PATH = os.path.join(MODELS_DIR, 'feature_scaler.pkl')
PCA_MODEL_PATH = os.path.join(MODELS_DIR, 'pca_model.pkl')

# Evaluation metrics
METRICS = ['accuracy', 'precision', 'recall',
           'f1_score', 'confusion_matrix', 'roc_auc']

# Logging configuration
LOG_LEVEL = 'INFO'
LOG_FILE = os.path.join(BASE_DIR, 'system.log')
