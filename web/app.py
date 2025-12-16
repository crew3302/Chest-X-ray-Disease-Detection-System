"""
Flask Web Application for Chest X-ray Disease Detection System
Complete backend API with all endpoints

Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

from src.modules.module2_classical_ml import FeatureExtractor, ClassicalMLClassifier
from src.modules.module1_preprocessing import ImagePreprocessor
from src.utils.config import *
import sys
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import numpy as np
import cv2
import json
import base64
from io import BytesIO
from PIL import Image
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Make PyTorch optional for faster startup
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Deep learning features will be disabled.")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


if TORCH_AVAILABLE:
    from src.modules.module3_deep_learning import DeepLearningModel, GradCAM, SaliencyMap


# Medical information for each condition
MEDICAL_INFO = {
    'NORMAL': {
        'description': 'No signs of pneumonia detected. Lung fields appear clear.',
        'characteristics': [
            'Clear lung fields with normal vasculature',
            'No infiltrates or consolidations',
            'Normal cardiac silhouette',
            'No pleural effusions'
        ],
        'severity': 'None',
        'recommendation': 'Routine health maintenance. Continue regular check-ups.',
        'color': '#10b981'
    },
    'BAC_PNEUMONIA': {
        'description': 'Bacterial pneumonia detected. Characterized by lobar consolidation.',
        'characteristics': [
            'Dense, homogeneous opacity (consolidation)',
            'Usually affects a single lobe',
            'Air bronchograms may be visible',
            'Sharp, well-defined borders'
        ],
        'severity': 'Moderate to Severe',
        'recommendation': 'Immediate medical attention required. Antibiotic treatment necessary.',
        'treatment': 'Antibiotics (typically 5-7 days), rest, hydration',
        'color': '#ef4444'
    },
    'VIR_PNEUMONIA': {
        'description': 'Viral pneumonia detected. Characterized by interstitial patterns.',
        'characteristics': [
            'Diffuse, bilateral interstitial infiltrates',
            'Reticular or ground-glass opacities',
            'Affects multiple lobes bilaterally',
            'Less dense than bacterial pneumonia'
        ],
        'severity': 'Mild to Moderate',
        'recommendation': 'Medical consultation advised. Supportive care and monitoring needed.',
        'treatment': 'Supportive care, rest, hydration, symptom management',
        'color': '#f59e0b'
    }
}


# Initialize Flask app
app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH
app.config['UPLOAD_FOLDER'] = UPLOADS_DIR


# Global model variables
preprocessor = None
feature_extractor = None
classical_model = None
classical_models_cache = {}  # Cache for multiple classical models
deep_model = None
deep_models_cache = {}  # Cache for multiple deep learning models
gradcam = None
gradcam_cache = {}  # Cache for GradCAM instances


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_classical_model(model_type='svm'):
    """Load a specific classical model (with caching)"""
    global classical_models_cache

    # Normalize model type to lowercase
    model_type = model_type.lower()

    if model_type not in CLASSICAL_MODELS:
        raise ValueError(
            f"Invalid model type. Choose from: {CLASSICAL_MODELS}")

    # Return cached model if already loaded
    if model_type in classical_models_cache:
        return classical_models_cache[model_type]

    # Load model from disk
    model_path = os.path.join(MODELS_DIR, f'classical_{model_type}_model.pkl')
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train it using: python scripts/train_classical.py {model_type}")

    model = ClassicalMLClassifier(model_type=model_type)
    model.load_model(model_path)

    # Cache the model
    classical_models_cache[model_type] = model
    print(f"✓ Loaded {model_type.upper()} model")

    return model


def load_deep_learning_model(model_name='densenet121'):
    """Load a specific deep learning model (with caching)"""
    global deep_models_cache, gradcam_cache

    # Normalize model name to lowercase
    model_name = model_name.lower()

    if model_name not in DEEP_LEARNING_MODELS:
        raise ValueError(
            f"Invalid model name. Choose from: {DEEP_LEARNING_MODELS}")

    # Return cached model if already loaded
    if model_name in deep_models_cache:
        return deep_models_cache[model_name], gradcam_cache.get(model_name)

    # Load model from disk
    model_path = os.path.join(MODELS_DIR, f'{model_name}_best.pth')
    if not os.path.exists(model_path):
        # Try alternative naming conventions
        alt_paths = [
            os.path.join(MODELS_DIR, f'{model_name}_quick.pth'),
            os.path.join(MODELS_DIR, f'{model_name}.pth')
        ]
        for alt_path in alt_paths:
            if os.path.exists(alt_path):
                model_path = alt_path
                break
        else:
            raise FileNotFoundError(
                f"Model not found: {model_path}. Train it using: python train_all_models.py")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepLearningModel(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        pretrained=False,
        device=device
    )
    model.load_checkpoint(model_path)
    print(f"✓ Loaded {model_name.upper()} model on {device}")

    # Initialize Grad-CAM
    gradcam_instance = None
    if model_name in GRADCAM_LAYER_NAMES:
        try:
            target_layer = GRADCAM_LAYER_NAMES[model_name]
            gradcam_instance = GradCAM(model.model, target_layer)
            print(f"✓ Grad-CAM initialized for {model_name}")
        except Exception as e:
            print(f"! Could not initialize Grad-CAM for {model_name}: {e}")

    # Cache the model and GradCAM
    deep_models_cache[model_name] = model
    if gradcam_instance:
        gradcam_cache[model_name] = gradcam_instance

    return model, gradcam_instance


def initialize_models():
    """Initialize all models at startup"""
    global preprocessor, feature_extractor, classical_model, deep_model, gradcam

    print("Initializing models...")

    # Initialize preprocessor
    preprocessor = ImagePreprocessor(target_size=IMG_SIZE[:2])
    print("✓ Preprocessor initialized")

    # Initialize feature extractor
    feature_extractor = FeatureExtractor()
    print("✓ Feature extractor initialized")

    # Load classical model if exists
    try:
        classical_model_path = CLASSICAL_MODEL_PATH
        if os.path.exists(classical_model_path):
            classical_model = ClassicalMLClassifier(model_type='svm')
            classical_model.load_model(classical_model_path)
            print("✓ Classical model loaded")
        else:
            print("! Classical model not found - will need to train first")
    except Exception as e:
        print(f"! Could not load classical model: {e}")

    # Load default deep learning model if exists
    if TORCH_AVAILABLE:
        try:
            # Try to load the first available model
            for model_name in DEEP_LEARNING_MODELS:
                model_path = os.path.join(MODELS_DIR, f'{model_name}_best.pth')
                alt_paths = [
                    os.path.join(MODELS_DIR, f'{model_name}_quick.pth'),
                    os.path.join(MODELS_DIR, f'{model_name}.pth')
                ]
                if os.path.exists(model_path) or any(os.path.exists(p) for p in alt_paths):
                    deep_model, gradcam = load_deep_learning_model(model_name)
                    print(f"✓ Default model set to {model_name.upper()}")
                    break
            else:
                print("! No deep learning models found - will need to train first")
        except Exception as e:
            print(f"! Could not load deep learning model: {e}")
    else:
        print("! PyTorch not available - deep learning features disabled")

    print("Model initialization complete!\n")


def image_to_base64(image):
    """Convert numpy image to base64 string"""
    if len(image.shape) == 2:  # Grayscale
        image_pil = Image.fromarray(image)
    else:
        image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    buffered = BytesIO()
    image_pil.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buffered = BytesIO()
    fig.savefig(buffered, format="png", dpi=100, bbox_inches='tight')
    buffered.seek(0)
    img_str = base64.b64encode(buffered.read()).decode()
    plt.close(fig)
    return f"data:image/png;base64,{img_str}"


# ========== ROUTES ==========

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models': {
            'preprocessor': preprocessor is not None,
            'classical_model': classical_model is not None,
            'deep_model': deep_model is not None,
            'gradcam': gradcam is not None
        }
    })


@app.route('/api/models/available', methods=['GET'])
def get_available_models():
    """Get list of available trained models"""
    available_deep_models = []
    available_classical_models = []

    # Check deep learning models
    for model_name in DEEP_LEARNING_MODELS:
        model_paths = [
            os.path.join(MODELS_DIR, f'{model_name}_best.pth'),
            os.path.join(MODELS_DIR, f'{model_name}_quick.pth'),
            os.path.join(MODELS_DIR, f'{model_name}.pth')
        ]
        if any(os.path.exists(p) for p in model_paths):
            available_deep_models.append(model_name)

    # Check classical models
    for model_type in CLASSICAL_MODELS:
        model_path = os.path.join(
            MODELS_DIR, f'classical_{model_type}_model.pkl')
        if os.path.exists(model_path):
            available_classical_models.append(model_type)

    return jsonify({
        'success': True,
        'deep_learning_models': available_deep_models,
        'classical_models': available_classical_models,
        'default_deep_model': available_deep_models[0] if available_deep_models else None,
        'default_classical_model': available_classical_models[0] if available_classical_models else None
    })


@app.route('/api/results/images', methods=['GET'])
def get_results_images():
    """Get all images from results folder"""
    try:
        images = []
        if os.path.exists(RESULTS_DIR):
            for filename in os.listdir(RESULTS_DIR):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                    filepath = os.path.join(RESULTS_DIR, filename)
                    # Get file modification time
                    mtime = os.path.getmtime(filepath)
                    date_str = datetime.fromtimestamp(
                        mtime).strftime('%Y-%m-%d %H:%M')

                    images.append({
                        'name': filename,
                        'path': f'/results/{filename}',
                        'url': f'/results/{filename}',
                        'date': date_str
                    })

        # Sort by date (newest first)
        images.sort(key=lambda x: x['date'], reverse=True)

        return jsonify({'success': True, 'images': images, 'count': len(images)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/results/<filename>')
def serve_result_image(filename):
    """Serve images from results folder"""
    return send_from_directory(RESULTS_DIR, filename)


# Initialize models when module is loaded
initialize_models()


@app.route('/api/upload', methods=['POST'])
def upload_image():
    """Upload and save image"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Load and get basic info
        image = cv2.imread(filepath)
        height, width = image.shape[:2]

        return jsonify({
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'width': int(width),
            'height': int(height)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/preprocess', methods=['POST'])
def preprocess_image():
    """Preprocess image and return visualization"""
    data = request.json
    filepath = data.get('filepath')
    pipeline = data.get('pipeline', 'complete')
    save_results = data.get('save', False)

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    try:
        saved_paths = None

        # If save is enabled, use the save pipeline function
        if save_results:
            output_dir = os.path.join(RESULTS_DIR, 'preprocessing')
            saved_paths = preprocessor.run_and_save_pipeline(
                filepath, pipeline, output_dir)

        # Load original
        original = preprocessor.load_image(filepath)
        resized = preprocessor.resize_image(original)

        # Apply preprocessing based on pipeline type
        results = {}

        if pipeline == 'complete':
            denoised = preprocessor.bilateral_filter(resized)
            clahe = preprocessor.clahe(denoised)
            normalized = preprocessor.intensity_normalization(clahe)
            edges = preprocessor.canny_edge_detection(normalized)
            lung_mask = preprocessor.segment_lung_fields(normalized)

            results = {
                'original': image_to_base64(resized),
                'denoised': image_to_base64(denoised),
                'clahe': image_to_base64(clahe),
                'normalized': image_to_base64(normalized),
                'edges': image_to_base64(edges),
                'lung_mask': image_to_base64(lung_mask)
            }

        elif pipeline == 'denoise':
            median = preprocessor.median_filter(resized)
            bilateral = preprocessor.bilateral_filter(resized)
            nlm = preprocessor.non_local_means_filter(resized)

            results = {
                'original': image_to_base64(resized),
                'median': image_to_base64(median),
                'bilateral': image_to_base64(bilateral),
                'nlm': image_to_base64(nlm)
            }

        elif pipeline == 'enhance':
            hist_eq = preprocessor.histogram_equalization(resized)
            clahe = preprocessor.clahe(resized)
            gamma = preprocessor.gamma_correction(resized)

            results = {
                'original': image_to_base64(resized),
                'histogram_eq': image_to_base64(hist_eq),
                'clahe': image_to_base64(clahe),
                'gamma': image_to_base64(gamma)
            }

        elif pipeline == 'edge':
            sobel = preprocessor.sobel_edge_detection(resized)
            canny = preprocessor.canny_edge_detection(resized)
            laplacian = preprocessor.laplacian_edge_detection(resized)
            prewitt = preprocessor.prewitt_edge_detection(resized)

            results = {
                'original': image_to_base64(resized),
                'sobel': image_to_base64(sobel),
                'canny': image_to_base64(canny),
                'laplacian': image_to_base64(laplacian),
                'prewitt': image_to_base64(prewitt)
            }

        response_data = {'success': True, 'results': results}
        if saved_paths:
            response_data['saved_paths'] = saved_paths
            response_data['message'] = f'Results saved to {output_dir}'

        return jsonify(response_data)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict/classical', methods=['POST'])
def predict_classical():
    """Predict using classical ML model"""
    data = request.json
    filepath = data.get('filepath')
    # Default to SVM if not specified, normalize to lowercase
    model_type = data.get('model_type', 'svm').lower()

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    try:
        # Load the requested model
        model = load_classical_model(model_type)

        # Preprocess
        processed = preprocessor.preprocess_pipeline(filepath)

        # Extract features
        features = feature_extractor.extract_all_features(processed)
        features = features.reshape(1, -1)

        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        # Prepare results
        results = {
            'model_type': model_type,
            'predicted_class': CLASSES[prediction],
            'predicted_index': int(prediction),
            'probabilities': {
                CLASSES[i]: float(prob) for i, prob in enumerate(probabilities)
            },
            'confidence': float(probabilities[prediction]),
            'medical_info': MEDICAL_INFO.get(CLASSES[prediction], {})
        }

        return jsonify({'success': True, 'results': results})

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict/deep', methods=['POST'])
def predict_deep():
    """Predict using deep learning model"""
    if not TORCH_AVAILABLE:
        return jsonify({'error': 'PyTorch not available. Please install: pip install torch torchvision'}), 503

    data = request.json
    filepath = data.get('filepath')
    # Default to first available model, normalize to lowercase
    model_name = data.get(
        'model_name', DEEP_LEARNING_MODELS[0] if DEEP_LEARNING_MODELS else 'densenet121').lower()

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    try:
        # Load the requested model using cache
        temp_model, _ = load_deep_learning_model(model_name)

        # Predict
        prediction, probabilities = temp_model.predict(filepath)

        # Prepare results
        results = {
            'predicted_class': CLASSES[prediction],
            'predicted_index': int(prediction),
            'probabilities': {
                CLASSES[i]: float(prob) for i, prob in enumerate(probabilities)
            },
            'confidence': float(probabilities[prediction]),
            'medical_info': MEDICAL_INFO.get(CLASSES[prediction], {}),
            'model_used': model_name
        }

        return jsonify({'success': True, 'results': results})

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/explain/gradcam', methods=['POST'])
def explain_gradcam():
    """Generate Grad-CAM explanation"""
    if not TORCH_AVAILABLE:
        return jsonify({'error': 'PyTorch not available. Deep learning features disabled.'}), 503

    data = request.json
    filepath = data.get('filepath')
    target_class = data.get('target_class')
    model_name = data.get(
        'model_name', DEEP_LEARNING_MODELS[0] if DEEP_LEARNING_MODELS else 'densenet121').lower()

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    try:
        # Load the requested model and its GradCAM
        model, gradcam_instance = load_deep_learning_model(model_name)

        if gradcam_instance is None:
            return jsonify({'error': f'Grad-CAM not available for {model_name}'}), 500

        # If no target class specified, predict first to get the predicted class
        if target_class is None:
            print("No target class provided, predicting...")
            prediction_idx, probabilities = model.predict(filepath)
            target_class = prediction_idx  # Use the index, not the class name
            target_class_name = CLASSES[prediction_idx]
            print(
                f"Using predicted class: {target_class_name} (index: {target_class})")
        else:
            # If target_class is a string (class name), convert to index
            if isinstance(target_class, str):
                target_class_name = target_class
                target_class = CLASSES.index(target_class)
            else:
                target_class_name = CLASSES[target_class]

        # Generate Grad-CAM (expects integer index)
        fig, cam = gradcam_instance.visualize(
            filepath, target_class=target_class)

        # Convert to base64
        gradcam_image = fig_to_base64(fig)

        return jsonify({
            'success': True,
            'gradcam': gradcam_image,
            'target_class': target_class_name,
            'model_used': model_name
        })

    except Exception as e:
        print(f"Grad-CAM error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/explain/saliency', methods=['POST'])
def explain_saliency():
    """Generate saliency map explanation"""
    if not TORCH_AVAILABLE:
        return jsonify({'error': 'PyTorch not available. Please install: pip install torch torchvision'}), 503

    data = request.json
    filepath = data.get('filepath')
    target_class = data.get('target_class')

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    if deep_model is None:
        return jsonify({'error': 'Deep learning model not loaded. Please train the model first using: python scripts\\train_deep_learning.py densenet121'}), 503

    try:
        # If no target class specified, predict first
        if target_class is None:
            prediction_idx, _ = deep_model.predict(filepath)
            target_class = prediction_idx  # Use the index, not the class name
            target_class_name = CLASSES[prediction_idx]
            print(
                f"Using predicted class for saliency: {target_class_name} (index: {target_class})")
        else:
            # If target_class is a string (class name), convert to index
            if isinstance(target_class, str):
                target_class_name = target_class
                target_class = CLASSES.index(target_class)
            else:
                target_class_name = CLASSES[target_class]

        # Generate saliency map (expects integer index)
        saliency_generator = SaliencyMap(deep_model.model)
        fig, saliency = saliency_generator.visualize(
            filepath, target_class=target_class)

        # Convert to base64
        saliency_image = fig_to_base64(fig)

        return jsonify({
            'success': True,
            'saliency': saliency_image,
            'target_class': target_class_name
        })

    except Exception as e:
        import traceback
        print(f"Saliency map error: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def compare_models():
    """Compare predictions from classical and deep models"""
    data = request.json
    filepath = data.get('filepath')

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    results = {}

    # Classical model prediction
    if classical_model is not None:
        try:
            processed = preprocessor.preprocess_pipeline(filepath)
            features = feature_extractor.extract_all_features(
                processed).reshape(1, -1)
            pred = classical_model.predict(features)[0]
            probs = classical_model.predict_proba(features)[0]

            results['classical'] = {
                'predicted_class': CLASSES[pred],
                'confidence': float(probs[pred]),
                'probabilities': {CLASSES[i]: float(p) for i, p in enumerate(probs)},
                'medical_info': MEDICAL_INFO.get(CLASSES[pred], {})
            }
        except Exception as e:
            results['classical'] = {'error': str(e)}

    # Deep learning model prediction
    if deep_model is not None:
        try:
            pred, probs = deep_model.predict(filepath)

            results['deep'] = {
                'predicted_class': CLASSES[pred],
                'confidence': float(probs[pred]),
                'probabilities': {CLASSES[i]: float(p) for i, p in enumerate(probs)},
                'medical_info': MEDICAL_INFO.get(CLASSES[pred], {})
            }
        except Exception as e:
            results['deep'] = {'error': str(e)}

    return jsonify({'success': True, 'results': results})


@app.route('/api/batch_analysis', methods=['POST'])
def batch_analysis():
    """Analyze batch of images"""
    data = request.json
    filepaths = data.get('filepaths', [])

    if not filepaths:
        return jsonify({'error': 'No filepaths provided'}), 400

    results = []

    for filepath in filepaths:
        if not os.path.exists(filepath):
            results.append({'filepath': filepath, 'error': 'File not found'})
            continue

        try:
            # Deep learning prediction
            if deep_model is not None:
                pred, probs = deep_model.predict(filepath)
                results.append({
                    'filepath': filepath,
                    'predicted_class': CLASSES[pred],
                    'confidence': float(probs[pred]),
                    'medical_info': MEDICAL_INFO.get(CLASSES[pred], {})
                })
            else:
                results.append(
                    {'filepath': filepath, 'error': 'Model not loaded'})

        except Exception as e:
            results.append({'filepath': filepath, 'error': str(e)})

    return jsonify({'success': True, 'results': results})


@app.route('/api/dataset/stats', methods=['GET'])
def dataset_statistics():
    """Get dataset statistics"""
    try:
        stats = {
            'train': {},
            'test': {}
        }

        # Training data
        if os.path.exists(TRAIN_DIR):
            for class_name in CLASSES:
                class_dir = os.path.join(TRAIN_DIR, class_name)
                if os.path.exists(class_dir):
                    count = len([f for f in os.listdir(
                        class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                    stats['train'][class_name] = count

        # Test data
        if os.path.exists(TEST_DIR):
            for class_name in CLASSES:
                class_dir = os.path.join(TEST_DIR, class_name)
                if os.path.exists(class_dir):
                    count = len([f for f in os.listdir(
                        class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                    stats['test'][class_name] = count

        return jsonify({'success': True, 'statistics': stats})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/models/info', methods=['GET'])
def models_info():
    """Get information about loaded models"""
    info = {
        'classical': {
            'loaded': classical_model is not None,
            'type': classical_model.model_type if classical_model else None
        },
        'deep': {
            'loaded': deep_model is not None,
            'name': deep_model.model_name if deep_model else None,
            'device': str(deep_model.device) if deep_model else None
        },
        'explainability': {
            'gradcam': gradcam is not None,
            'saliency': deep_model is not None
        }
    }

    return jsonify({'success': True, 'info': info})


@app.route('/api/filters/available', methods=['GET'])
def get_available_filters():
    """Get list of all available filters and their parameters"""
    filters = {
        'gaussian': {
            'name': 'Gaussian Filter',
            'description': 'Smoothing filter using Gaussian function',
            'parameters': {
                'sigma': {'type': 'float', 'default': 1.0, 'min': 0.5, 'max': 3.0, 'description': 'Standard deviation'},
                'kernel_size': {'type': 'int', 'default': 5, 'options': [3, 5, 7, 9], 'description': 'Kernel size (odd numbers)'}
            }
        },
        'median': {
            'name': 'Median Filter',
            'description': 'Non-linear filter for impulse noise removal',
            'parameters': {
                'kernel_size': {'type': 'int', 'default': 5, 'options': [3, 5, 7, 9], 'description': 'Kernel size'}
            }
        },
        'bilateral': {
            'name': 'Bilateral Filter',
            'description': 'Edge-preserving smoothing filter',
            'parameters': {
                'd': {'type': 'int', 'default': 9, 'min': 5, 'max': 15, 'description': 'Diameter of pixel neighborhood'},
                'sigma_color': {'type': 'int', 'default': 75, 'min': 50, 'max': 150, 'description': 'Color space sigma'},
                'sigma_space': {'type': 'int', 'default': 75, 'min': 50, 'max': 150, 'description': 'Coordinate space sigma'}
            }
        },
        'nlm': {
            'name': 'Non-Local Means',
            'description': 'Advanced denoising algorithm',
            'parameters': {
                'h': {'type': 'int', 'default': 10, 'min': 5, 'max': 25, 'description': 'Filter strength'},
                'search_window': {'type': 'int', 'default': 21, 'min': 15, 'max': 31, 'description': 'Search window size'},
                'block_size': {'type': 'int', 'default': 7, 'min': 5, 'max': 11, 'description': 'Block size'}
            }
        },
        'clahe': {
            'name': 'CLAHE',
            'description': 'Contrast Limited Adaptive Histogram Equalization',
            'parameters': {
                'clip_limit': {'type': 'float', 'default': 2.0, 'min': 1.0, 'max': 5.0, 'description': 'Clipping threshold'},
                'tile_size': {'type': 'string', 'default': '8,8', 'description': 'Tile grid size (width,height)'}
            }
        },
        'histeq': {
            'name': 'Histogram Equalization',
            'description': 'Global contrast enhancement',
            'parameters': {}
        },
        'gamma': {
            'name': 'Gamma Correction',
            'description': 'Power-law transformation for brightness',
            'parameters': {
                'gamma': {'type': 'float', 'default': 1.0, 'min': 0.5, 'max': 2.5, 'description': 'Gamma value'}
            }
        },
        'sharpen': {
            'name': 'Sharpening Filter',
            'description': 'Enhance image details',
            'parameters': {
                'strength': {'type': 'float', 'default': 1.0, 'min': 0.5, 'max': 2.0, 'description': 'Sharpening strength'}
            }
        },
        'box': {
            'name': 'Box Filter',
            'description': 'Simple averaging filter',
            'parameters': {
                'kernel_size': {'type': 'int', 'default': 5, 'options': [3, 5, 7, 9], 'description': 'Kernel size'}
            }
        },
        'sobel': {
            'name': 'Sobel Edge Detection',
            'description': 'First-order derivative edge detector',
            'parameters': {}
        },
        'canny': {
            'name': 'Canny Edge Detection',
            'description': 'Multi-stage edge detection algorithm',
            'parameters': {
                'threshold1': {'type': 'int', 'default': 50, 'min': 20, 'max': 200, 'description': 'Lower threshold'},
                'threshold2': {'type': 'int', 'default': 150, 'min': 50, 'max': 300, 'description': 'Upper threshold'}
            }
        },
        'laplacian': {
            'name': 'Laplacian Edge Detection',
            'description': 'Second-order derivative edge detector',
            'parameters': {}
        },
        'prewitt': {
            'name': 'Prewitt Edge Detection',
            'description': 'Edge detection using Prewitt kernels',
            'parameters': {}
        }
    }

    presets = {
        'medical': {
            'name': 'Medical Enhancement',
            'description': 'Optimized for medical diagnosis',
            'filters': [
                {'type': 'bilateral', 'params': {
                    'd': 9, 'sigma_color': 75, 'sigma_space': 75}},
                {'type': 'clahe', 'params': {'clip_limit': 3.0, 'tile_size': '8,8'}},
                {'type': 'sharpen', 'params': {'strength': 1.2}}
            ]
        },
        'edge': {
            'name': 'Edge Detection',
            'description': 'Highlight anatomical structures',
            'filters': [
                {'type': 'gaussian', 'params': {'sigma': 1.5, 'kernel_size': 5}},
                {'type': 'histeq', 'params': {}},
                {'type': 'canny', 'params': {'threshold1': 80, 'threshold2': 180}}
            ]
        },
        'denoise': {
            'name': 'Aggressive Denoising',
            'description': 'Remove severe noise',
            'filters': [
                {'type': 'nlm', 'params': {
                    'h': 15, 'search_window': 21, 'block_size': 7}},
                {'type': 'median', 'params': {'kernel_size': 5}},
                {'type': 'gamma', 'params': {'gamma': 1.2}}
            ]
        },
        'minimal': {
            'name': 'Minimal Processing',
            'description': 'Light enhancement only',
            'filters': [
                {'type': 'gaussian', 'params': {'sigma': 0.5, 'kernel_size': 3}},
                {'type': 'clahe', 'params': {'clip_limit': 1.5, 'tile_size': '16,16'}}
            ]
        }
    }

    return jsonify({
        'success': True,
        'filters': filters,
        'presets': presets
    })


@app.route('/api/filters/apply', methods=['POST'])
def apply_custom_filters():
    """Apply user-selected filters to image"""
    data = request.json
    filepath = data.get('filepath')
    filters = data.get('filters', [])

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    if not filters:
        return jsonify({'error': 'No filters specified'}), 400

    try:
        # Convert tile_size strings to tuples for CLAHE
        for filter_config in filters:
            if filter_config['type'] == 'clahe' and 'tile_size' in filter_config.get('params', {}):
                tile_str = filter_config['params']['tile_size']
                if isinstance(tile_str, str):
                    parts = tile_str.split(',')
                    filter_config['params']['tile_size'] = (
                        int(parts[0]), int(parts[1]))

        # Load original image
        original = preprocessor.load_image(filepath)
        original_resized = preprocessor.resize_image(original)

        # Apply custom filter pipeline
        result = preprocessor.apply_custom_filter_pipeline(filepath, filters)

        # Calculate quality metrics
        psnr = preprocessor.calculate_psnr(original_resized, result)
        ssim = preprocessor.calculate_ssim(original_resized, result)

        # Create comparison visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(original_resized, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(result, cmap='gray')
        pipeline_desc = ' → '.join([f['type'] for f in filters])
        axes[1].set_title(f'Processed\n{pipeline_desc}')
        axes[1].axis('off')

        plt.tight_layout()
        comparison_img = fig_to_base64(fig)

        return jsonify({
            'success': True,
            'result': image_to_base64(result),
            'original': image_to_base64(original_resized),
            'comparison': comparison_img,
            'metrics': {
                'psnr': float(psnr) if psnr is not None else None,
                'ssim': float(ssim) if ssim is not None else None
            },
            'pipeline': pipeline_desc
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/filters/preset/<preset_name>', methods=['POST'])
def apply_preset_filter(preset_name):
    """Apply a preset filter pipeline"""
    data = request.json
    filepath = data.get('filepath')

    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Invalid file path'}), 400

    # Define presets
    presets = {
        'medical': [
            {'type': 'bilateral', 'params': {
                'd': 9, 'sigma_color': 75, 'sigma_space': 75}},
            {'type': 'clahe', 'params': {
                'clip_limit': 3.0, 'tile_size': (8, 8)}},
            {'type': 'sharpen', 'params': {'strength': 1.2}}
        ],
        'edge': [
            {'type': 'gaussian', 'params': {'sigma': 1.5, 'kernel_size': 5}},
            {'type': 'histeq', 'params': {}},
            {'type': 'canny', 'params': {'threshold1': 80, 'threshold2': 180}}
        ],
        'denoise': [
            {'type': 'nlm', 'params': {'h': 15, 'search_window': 21, 'block_size': 7}},
            {'type': 'median', 'params': {'kernel_size': 5}},
            {'type': 'gamma', 'params': {'gamma': 1.2}}
        ],
        'minimal': [
            {'type': 'gaussian', 'params': {'sigma': 0.5, 'kernel_size': 3}},
            {'type': 'clahe', 'params': {
                'clip_limit': 1.5, 'tile_size': (16, 16)}}
        ]
    }

    if preset_name not in presets:
        return jsonify({'error': f'Unknown preset: {preset_name}'}), 400

    try:
        # Apply preset pipeline
        filters = presets[preset_name]

        original = preprocessor.load_image(filepath)
        original_resized = preprocessor.resize_image(original)
        result = preprocessor.apply_custom_filter_pipeline(filepath, filters)

        # Calculate metrics
        psnr = preprocessor.calculate_psnr(original_resized, result)
        ssim = preprocessor.calculate_ssim(original_resized, result)

        return jsonify({
            'success': True,
            'result': image_to_base64(result),
            'original': image_to_base64(original_resized),
            'metrics': {
                'psnr': float(psnr) if psnr is not None else None,
                'ssim': float(ssim) if ssim is not None else None
            },
            'preset': preset_name,
            'filters': filters
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Keypoint detection endpoints removed to align with proposal scope (Module 2 focuses on texture/shape/statistical features)


@app.route('/static/<path:path>')
def send_static(path):
    """Serve static files"""
    return send_from_directory(STATIC_DIR, path)


@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    """Serve uploaded files"""
    return send_from_directory(UPLOADS_DIR, filename)


# Error handlers
@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'error': 'File too large (max 16MB)'}), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Initialize models at startup
    initialize_models()

    # Run app
    print(f"\n{'='*60}")
    print("CHEST X-RAY DISEASE DETECTION SYSTEM")
    print("Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman")
    print(f"{'='*60}\n")
    print(f"Starting server on http://{FLASK_HOST}:{FLASK_PORT}")
    print(f"Press Ctrl+C to stop\n")

    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG
    )
