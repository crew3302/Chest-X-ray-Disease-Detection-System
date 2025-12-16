"""
Computer Vision Modules Package
"""

from .module1_preprocessing import ImagePreprocessor
from .module2_classical_ml import FeatureExtractor, ClassicalMLClassifier

# Deep learning imports are optional and loaded on demand
try:
    from .module3_deep_learning import DeepLearningModel, GradCAM, SaliencyMap
    __all__ = [
        'ImagePreprocessor',
        'FeatureExtractor', 
        'ClassicalMLClassifier',
        'DeepLearningModel',
        'GradCAM',
        'SaliencyMap'
    ]
except ImportError:
    __all__ = [
        'ImagePreprocessor',
        'FeatureExtractor', 
        'ClassicalMLClassifier'
    ]
