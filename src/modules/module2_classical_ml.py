import cv2
import numpy as np
from skimage import feature, measure
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from scipy import stats
from scipy.stats import skew, kurtosis
import joblib
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Make mahotas optional (requires C++ compiler on Windows). If unavailable, fallback silently.
try:
    import mahotas as mh
    MAHOTAS_AVAILABLE = True
except ImportError:
    MAHOTAS_AVAILABLE = False


class FeatureExtractor:
    """
    Extract classical computer vision features from chest X-ray images
    Includes texture, shape, and statistical descriptors
    """

    def __init__(self):
        self.feature_names = []

    # ========== TEXTURE FEATURES ==========

    def extract_glcm_features(self, image, distances=[1, 3, 5], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
        """
        Extract Gray Level Co-occurrence Matrix (GLCM) features
        Returns: contrast, correlation, energy, homogeneity, entropy
        """
        features = []
        feature_names = []

        # Ensure image is uint8
        if image.dtype != np.uint8:
            image = (image / image.max() * 255).astype(np.uint8)

        # Compute GLCM
        glcm = graycomatrix(image, distances=distances, angles=angles,
                            levels=256, symmetric=True, normed=True)

        # Extract properties
        properties = ['contrast', 'dissimilarity',
                      'homogeneity', 'energy', 'correlation', 'ASM']

        for prop in properties:
            values = graycoprops(glcm, prop)
            features.extend([
                values.mean(),
                values.std(),
                values.max(),
                values.min()
            ])
            feature_names.extend([
                f'glcm_{prop}_mean',
                f'glcm_{prop}_std',
                f'glcm_{prop}_max',
                f'glcm_{prop}_min'
            ])

        return np.array(features), feature_names

    def extract_lbp_features(self, image, num_points=24, radius=3, n_bins=256):
        """
        Extract Local Binary Pattern (LBP) histogram features
        """
        # Compute LBP
        lbp = local_binary_pattern(image, num_points, radius, method='uniform')

        # Compute histogram
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins,
                               range=(0, n_bins), density=True)

        # Extract statistics from histogram
        features = [
            hist.mean(),
            hist.std(),
            hist.max(),
            hist.min(),
            skew(hist),
            kurtosis(hist)
        ]

        feature_names = [
            'lbp_hist_mean', 'lbp_hist_std', 'lbp_hist_max',
            'lbp_hist_min', 'lbp_hist_skew', 'lbp_hist_kurtosis'
        ]

        return np.array(features), feature_names

    def extract_haralick_features(self, image):
        """
        Extract Haralick texture features (alternative to GLCM)
        """
        if MAHOTAS_AVAILABLE:
            try:
                features = mh.features.haralick(image).mean(axis=0)
                feature_names = [f'haralick_{i}' for i in range(len(features))]
                return features, feature_names
            except Exception:
                pass
        # Fallback to GLCM if mahotas not available
        return self.extract_glcm_features(image)

    # ========== SHAPE FEATURES ==========

    def extract_hu_moments(self, image, mask=None):
        """
        Extract Hu's 7 invariant moments from segmented region
        """
        if mask is None:
            # Create binary mask using Otsu's thresholding
            _, mask = cv2.threshold(
                image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Calculate moments
        moments = cv2.moments(mask)

        # Calculate Hu moments
        hu_moments = cv2.HuMoments(moments).flatten()

        # Log transform for better scale
        hu_moments = -np.sign(hu_moments) * \
            np.log10(np.abs(hu_moments) + 1e-10)

        feature_names = [f'hu_moment_{i+1}' for i in range(7)]

        return hu_moments, feature_names

    def extract_geometric_features(self, image, mask=None):
        """
        Extract geometric features from segmented lung region
        """
        if mask is None:
            _, mask = cv2.threshold(
                image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            # Return zeros if no contours found
            features = np.zeros(8)
        else:
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)

            # Calculate features
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)

            # Bounding rectangle
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = float(w) / h if h != 0 else 0
            rect_area = w * h
            extent = float(area) / rect_area if rect_area != 0 else 0

            # Convex hull
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area != 0 else 0

            # Equivalent diameter
            equiv_diameter = np.sqrt(4 * area / np.pi)

            # Circularity
            circularity = 4 * np.pi * area / \
                (perimeter ** 2) if perimeter != 0 else 0

            features = np.array([
                area,
                perimeter,
                aspect_ratio,
                extent,
                solidity,
                equiv_diameter,
                circularity,
                area / (image.shape[0] * image.shape[1])  # Normalized area
            ])

        feature_names = [
            'geo_area', 'geo_perimeter', 'geo_aspect_ratio', 'geo_extent',
            'geo_solidity', 'geo_equiv_diameter', 'geo_circularity', 'geo_norm_area'
        ]

        return features, feature_names

    # ========== STATISTICAL FEATURES ==========

    def extract_statistical_features(self, image, mask=None):
        """
        Extract statistical features from pixel intensities
        """
        if mask is not None:
            pixels = image[mask > 0]
        else:
            pixels = image.flatten()

        if len(pixels) == 0:
            return np.zeros(10), []

        features = [
            np.mean(pixels),
            np.std(pixels),
            np.var(pixels),
            np.median(pixels),
            np.min(pixels),
            np.max(pixels),
            np.ptp(pixels),  # Peak to peak (range)
            skew(pixels),
            kurtosis(pixels),
            stats.entropy(np.histogram(pixels, bins=256)[0] + 1e-10)
        ]

        feature_names = [
            'stat_mean', 'stat_std', 'stat_var', 'stat_median',
            'stat_min', 'stat_max', 'stat_range', 'stat_skew',
            'stat_kurtosis', 'stat_entropy'
        ]

        return np.array(features), feature_names

    def extract_histogram_features(self, image, bins=256):
        """
        Extract features from intensity histogram
        """
        hist, _ = np.histogram(image.flatten(), bins=bins,
                               range=(0, 256), density=True)

        # Calculate histogram statistics
        features = [
            hist.mean(),
            hist.std(),
            hist.max(),
            hist.min(),
            skew(hist),
            kurtosis(hist),
            np.argmax(hist),  # Mode
            np.sum(hist * np.arange(bins))  # Weighted mean
        ]

        feature_names = [
            'hist_mean', 'hist_std', 'hist_max', 'hist_min',
            'hist_skew', 'hist_kurtosis', 'hist_mode', 'hist_weighted_mean'
        ]

        return np.array(features), feature_names

    # ========== COMBINED FEATURE EXTRACTION ==========

    def extract_all_features(self, image, mask=None, include_texture=True,
                             include_shape=True, include_statistical=True):
        """
        Extract all classical features from an image
        """
        all_features = []
        all_feature_names = []

        # Texture features
        if include_texture:
            glcm_feat, glcm_names = self.extract_glcm_features(image)
            all_features.extend(glcm_feat)
            all_feature_names.extend(glcm_names)

            lbp_feat, lbp_names = self.extract_lbp_features(image)
            all_features.extend(lbp_feat)
            all_feature_names.extend(lbp_names)

        # Shape features
        if include_shape:
            hu_feat, hu_names = self.extract_hu_moments(image, mask)
            all_features.extend(hu_feat)
            all_feature_names.extend(hu_names)

            geo_feat, geo_names = self.extract_geometric_features(image, mask)
            all_features.extend(geo_feat)
            all_feature_names.extend(geo_names)

        # Statistical features
        if include_statistical:
            stat_feat, stat_names = self.extract_statistical_features(
                image, mask)
            all_features.extend(stat_feat)
            all_feature_names.extend(stat_names)

            hist_feat, hist_names = self.extract_histogram_features(image)
            all_features.extend(hist_feat)
            all_feature_names.extend(hist_names)

        self.feature_names = all_feature_names
        return np.array(all_features)


class ClassicalMLClassifier:
    """
    Train and evaluate classical machine learning classifiers
    """

    def __init__(self, model_type='svm'):
        self.model_type = model_type
        self.model = self._create_model(model_type)
        self.scaler = StandardScaler()
        self.pca = None
        self.mi_selector = None  # Mutual Information selector
        self.feature_extractor = FeatureExtractor()

    def _create_model(self, model_type):
        """Create classifier based on type with optimized hyperparameters"""
        if model_type == 'svm':
            # Optimized SVM: RBF kernel with class_weight for imbalanced data
            return SVC(kernel='rbf', C=10.0, gamma='scale',
                       class_weight='balanced', probability=True,
                       cache_size=1000, random_state=42)
        elif model_type == 'random_forest':
            # Optimized Random Forest: more trees, controlled depth for medical imaging
            return RandomForestClassifier(n_estimators=200, max_depth=20,
                                          min_samples_split=5, min_samples_leaf=2,
                                          max_features='sqrt', class_weight='balanced',
                                          random_state=42, n_jobs=-1)
        elif model_type == 'knn':
            # Optimized k-NN: optimal k for medical classification
            return KNeighborsClassifier(n_neighbors=7, weights='distance',
                                        metric='minkowski', p=2, n_jobs=-1)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def fit(self, X, y, apply_pca=True, n_components=100, apply_mi=True, mi_k_best=150):
        """
        Train the classifier with optional feature selection

        Args:
            X: Feature matrix
            y: Labels
            apply_pca: Apply PCA for dimensionality reduction
            n_components: Number of PCA components
            apply_mi: Apply mutual information feature selection before PCA
            mi_k_best: Number of top features to select via mutual information
        """
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)

        # Apply Mutual Information feature selection if requested (Proposal Module 2 requirement)
        if apply_mi:
            k_best = min(mi_k_best, X_scaled.shape[1])
            self.mi_selector = SelectKBest(
                score_func=mutual_info_classif, k=k_best)
            X_scaled = self.mi_selector.fit_transform(X_scaled, y)
            print(
                f"Mutual Information: Selected {k_best} most discriminative features from {X.shape[1]}")

        # Apply PCA if requested
        if apply_pca:
            self.pca = PCA(n_components=min(
                n_components, X_scaled.shape[1], X_scaled.shape[0]))
            X_reduced = self.pca.fit_transform(X_scaled)
            print(
                f"PCA: Reduced from {X_scaled.shape[1]} to {X_reduced.shape[1]} features")
            print(
                f"Explained variance ratio: {self.pca.explained_variance_ratio_.sum():.4f}")
        else:
            X_reduced = X_scaled

        # Train model
        self.model.fit(X_reduced, y)

        return self

    def predict(self, X):
        """Make predictions on new data"""
        X_scaled = self.scaler.transform(X)

        # Apply MI selection if fitted
        if self.mi_selector is not None:
            X_scaled = self.mi_selector.transform(X_scaled)

        if self.pca is not None:
            X_reduced = self.pca.transform(X_scaled)
        else:
            X_reduced = X_scaled
        return self.model.predict(X_reduced)

    def predict_proba(self, X):
        """Predict class probabilities"""
        X_scaled = self.scaler.transform(X)

        # Apply MI selection if fitted
        if self.mi_selector is not None:
            X_scaled = self.mi_selector.transform(X_scaled)

        if self.pca is not None:
            X_reduced = self.pca.transform(X_scaled)
        else:
            X_reduced = X_scaled

        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_reduced)
        else:
            # For models without predict_proba, return one-hot encoded predictions
            preds = self.model.predict(X_reduced)
            n_classes = len(np.unique(preds))
            proba = np.zeros((len(preds), n_classes))
            proba[np.arange(len(preds)), preds] = 1
            return proba

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        return metrics

    def save_model(self, filepath):
        """Save trained model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'pca': self.pca,
            'mi_selector': self.mi_selector,  # Include MI selector in saved model
            'model_type': self.model_type,
            'feature_names': self.feature_extractor.feature_names
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """Load trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.pca = model_data['pca']
        # Handle backward compatibility
        self.mi_selector = model_data.get('mi_selector', None)
        self.model_type = model_data['model_type']
        if 'feature_names' in model_data:
            self.feature_extractor.feature_names = model_data['feature_names']
        print(f"Model loaded from {filepath}")
        return self

    def plot_confusion_matrix(self, y_test, y_pred, class_names, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {self.model_type.upper()}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return plt.gcf()


if __name__ == "__main__":
    # Test feature extractor
    extractor = FeatureExtractor()
    print("Feature Extractor Module loaded successfully!")
